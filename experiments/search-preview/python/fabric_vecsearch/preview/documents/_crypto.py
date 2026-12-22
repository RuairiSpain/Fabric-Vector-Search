"""Tier 4 customer-managed keys: client-side envelope encryption of retrievable-only fields.

* A 256-bit data key (DEK), generated on the client, is wrapped by Azure Key Vault
  (RSA-OAEP-256, `wrapkey` / `unwrapkey`) and stored wrapped in the registry. Plain DEKs are
  not cached between operations. Key Vault receives the DEK over TLS when wrapping it.
* Fields that are retrievable but not searchable, filterable, sortable or facetable (and not
  the key or a vector) are encrypted with AES-256-GCM before upload; values are bound to the
  index, field and document key (associated data), so ciphertext cannot be swapped.
* Searchable / filterable fields and vectors cannot be encrypted client-side (the engine must
  read them): they rely on OneLake / Eventhouse encryption at rest, and on workspace
  customer-managed keys where your Fabric capacity supports them.
* Data-key rotation: each data key has an id. Values written since 0.9 carry it
  ("fvsenc:v2:<key id>:..."); older values ("fvsenc:v1:...") belong to key "k0". The registry
  keeps every key ID (kind dataKeyVersion, rewrap appends a new envelope for that ID) and the active key
  (kind dataKey). SearchIndexClient.fabric_rotate_data_key(reencrypt=False) adds a key for
  future writes; it does not re-encrypt stored values or retire their keys.
Needs the `cryptography` package (pip extra: crypto).
"""
from __future__ import annotations

import base64
import json
import os
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from ._destinations import KV_SCOPE, https_destination, vault_origin
from ._errors import HttpResponseError

PREFIX = "fvsenc:v1:"          # legacy values: data key "k0"
PREFIX2 = "fvsenc:v2:"         # fvsenc:v2:<key id>:<base64url(nonce + ciphertext)>
ANY_PREFIX = "fvsenc:"
FIRST_KEY_ID = "k0"
_KEY_ID = re.compile(r"[A-Za-z0-9_-]{1,32}")
_KEY_NAME = re.compile(r"[A-Za-z0-9-]{1,127}")


def _b64u(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _unb64u(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def encrypted_fields(index) -> List[str]:
    if not getattr(index, "encryption_key", None):
        return []
    out = []
    for f in index.fields:
        if f.key or f.is_vector or f.searchable or f.filterable or f.sortable or f.facetable or not f.retrievable:
            continue
        if f.permission_filter:
            continue
        out.append(f.name)
    return out


class KeyVaultKeyWrapper:
    """wrap/unwrap with Key Vault REST (api-version 7.4) and the client's Entra ID credential.

    The Key Vault token is only ever sent to the configured vault: a wrapped key's 'kid' must be
    https, on exactly the vault's host, and name the configured key."""

    def __init__(self, http, credential, key):
        self.http, self.cred = http, credential
        self._origin = vault_origin(key.vault_uri)
        self._name, self._version = key.key_name, key.key_version
        if not _KEY_NAME.fullmatch(self._name) or self._version and not _KEY_NAME.fullmatch(self._version):
            raise ValueError("invalid Key Vault key name or version")

    def _base(self) -> str:
        return f"{self._origin}/keys/{self._name}"

    def _url(self, op: str) -> str:
        ver = f"/{self._version}" if self._version else ""
        return f"{self._base()}{ver}/{op}?api-version=7.4"

    def _kid_url(self, kid: str, op: str, *, version=None) -> str:
        u, origin = https_destination(kid)
        if origin != self._origin or "?" in kid:
            raise ValueError("wrapped key does not belong to the configured vault")
        parts = u.path.split("/")
        if len(parts) != 4 or parts[:3] != ["", "keys", self._name] or not _KEY_NAME.fullmatch(parts[3]):
            raise ValueError("wrapped key does not name the configured Key Vault key")
        if version and parts[3] != version:
            raise ValueError("wrapped key does not name the requested Key Vault version")
        return f"{self._base()}/{parts[3]}/{op}?api-version=7.4"

    def wrap(self, dek: bytes) -> Dict[str, str]:
        r = self._call(self._url("wrapkey"), "wrap", _b64u(dek))
        self._kid_url(r["kid"], "unwrapkey", version=self._version)
        return {"kid": r["kid"], "value": r["value"], "alg": "RSA-OAEP-256"}

    def unwrap(self, wrapped: Dict[str, str]) -> bytes:
        url = self._kid_url(wrapped.get("kid"), "unwrapkey")
        if wrapped.get("alg", "RSA-OAEP-256") != "RSA-OAEP-256":
            raise ValueError("unsupported Key Vault wrapping algorithm")
        r = self._call(url, "unwrap", wrapped["value"])
        return _unb64u(r["value"])

    def _call(self, url, operation, value):
        try:
            return self.http.send("POST", url, self._headers(),
                                  json_body={"alg": "RSA-OAEP-256", "value": value}).json()
        except HttpResponseError as e:
            raise type(e)(f"Key Vault data-key {operation} failed", status_code=e.status_code,
                          request_id=e.request_id) from None
        except ValueError:
            raise ValueError(f"invalid Key Vault data-key {operation} response or credential") from None

    def _headers(self):
        from .credentials import auth_headers
        if not callable(getattr(self.cred, "token", None)):
            raise ValueError("Key Vault REST requires a token credential")
        return auth_headers(self.cred, KV_SCOPE)


class DataKeyMissing(RuntimeError):

    """The index's wrapped data key could not be found, and creating a new one is not allowed."""


def key_id_of(value: Any) -> Optional[str]:
    """The data key id an encrypted value was written with (None if the value is not encrypted)."""
    if not isinstance(value, str):
        return None
    if value.startswith(PREFIX):
        return FIRST_KEY_ID
    if value.startswith(PREFIX2):
        kid, sep, _ = value[len(PREFIX2):].partition(":")
        return kid if sep and _KEY_ID.fullmatch(kid) else None
    return None


def _record_id(w: dict) -> str:
    if not isinstance(w, dict):
        raise DataKeyMissing("invalid wrapped data-key record")
    key_id = w.get("keyId", FIRST_KEY_ID)
    if not isinstance(key_id, str) or not _KEY_ID.fullmatch(key_id):
        raise DataKeyMissing("invalid wrapped data-key ID")
    return key_id


def _wrapped_record(w: dict, *, expected=None, legacy=False) -> dict:
    key_id = _record_id(w)
    if (expected is not None and key_id != expected or not legacy and "keyId" not in w
            or set(w) - {"kid", "value", "alg", "keyId"}
            or not isinstance(w.get("value"), str) or not w["value"]
            or any(not isinstance(w[k], str) or not w[k] for k in ("kid", "alg") if k in w)):
        raise DataKeyMissing("invalid or mismatched wrapped data-key record")
    return w


class FieldCipher:
    """AES-256-GCM for retrievable-only fields with data keys (DEKs) per index.

    Storage (callables, so the engine decides where the registry is):
    * load_wrapped() / save_wrapped(w): the ACTIVE wrapped key ({"kid", "value", "alg", "keyId"}).
      load_wrapped must raise on read errors, not return None.
    * load_keys() -> {key id: wrapped} / save_key(key_id, wrapped or None): every key, one record
      per id; a replacement for the same ID must wrap the same key. Default: kept in memory.
      Persistent engines can also provide an exact per-ID read; ambiguous and deleted records raise.

    A new first DEK is created only for encryption (never to decrypt), and only when can_create()
    agrees. The registry is read back after saving. Serialize first uploads and rotations
    across independent writers. The registry and wrapper are consulted for each key use: there is
    no persistent plaintext key cache and no stale fallback after a failed lookup/unwrap."""

    def __init__(self, index, wrapper, load_wrapped: Callable[[], Optional[dict]], save_wrapped: Callable[[dict], None],
                 can_create: Optional[Callable[[], bool]] = None,
                 load_keys: Optional[Callable[[], Dict[str, dict]]] = None,
                 save_key: Optional[Callable[[str, Optional[dict]], None]] = None, key_lock=None, *,
                 load_key: Optional[Callable[[str], Optional[dict]]] = None, allow_retirement=True,
                 expected_key_ids=None):
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM   # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise ImportError("encryption_key needs the 'cryptography' package (pip install fabric-vecsearch-preview[crypto])") from e
        self.index, self.wrapper = index, wrapper
        self._load, self._save = load_wrapped, save_wrapped
        self._can_create = can_create or (lambda: True)
        if load_keys is None or save_key is None:
            mem: Dict[str, dict] = {}
            load_keys = lambda: dict(mem)                                        # noqa: E731
            save_key = lambda i, w: mem.pop(i, None) if w is None else mem.__setitem__(i, w)  # noqa: E731
        self._load_keys, self._save_key = load_keys, save_key
        self._read_version = load_key or (lambda i: self._load_keys().get(i))
        self._require_version = load_key is not None
        self._allow_retirement = allow_retirement
        self._expected_key_ids = expected_key_ids
        self._lock = key_lock if key_lock is not None else threading.Lock()
        self.fields = set(encrypted_fields(index))

    # ---------------------------------------------------------------- keys
    def _unwrap(self, w: dict) -> bytes:
        dek = self.wrapper.unwrap({k: w[k] for k in ("kid", "value", "alg") if k in w})
        if len(dek) != 32:
            raise ValueError("unwrapped data key is not a 256-bit key")
        return dek

    def _version(self, key_id: str) -> Optional[dict]:
        record = self._read_version(key_id)
        return _wrapped_record(record, expected=key_id) if record is not None else None

    def _verified_version(self, key_id: str, expected: dict, dek: bytes) -> None:
        record = self._version(key_id)
        if record != expected:
            raise DataKeyMissing("wrapped data-key version was not confirmed")
        if self._unwrap(record) != dek:
            raise DataKeyMissing("wrapped data-key version does not unwrap to the original key")

    def _confirm_active(self, key_id: str, record: dict, dek: bytes) -> None:
        if self._load() != record:
            raise DataKeyMissing("active wrapped data key was not confirmed")
        self._verified_version(key_id, record, dek)

    def _publish_key(self, key_id: str, record: dict, dek: bytes) -> None:
        self._verified_version(key_id, record, dek)
        self._save(record)
        self._confirm_active(key_id, record, dek)

    def _wrap(self, key_id: str, dek: bytes) -> dict:
        record = _wrapped_record(dict(self.wrapper.wrap(dek), keyId=key_id), expected=key_id)
        if self._unwrap(record) != dek:
            raise DataKeyMissing("wrapper did not preserve the data key")
        return record

    def _create_first(self) -> dict:
        if not self._can_create():
            raise DataKeyMissing("first-key creation or recovery requires confirmed empty-index initialization")
        keys = self._load_keys()
        mine = self._version(FIRST_KEY_ID)
        if set(keys) != ({FIRST_KEY_ID} if mine is not None else set()) or (
                mine is not None and keys[FIRST_KEY_ID] != mine):
            raise DataKeyMissing("missing active key with ambiguous version history; restore original wrapped records")
        if mine is None:
            dek = os.urandom(32)
            mine = self._wrap(FIRST_KEY_ID, dek)
            self._save_key(FIRST_KEY_ID, mine)
        else:
            dek = self._unwrap(mine)
        if self._load() is not None:
            raise DataKeyMissing("active data key changed during initialization; reconcile the registry")
        self._publish_key(FIRST_KEY_ID, mine, dek)
        return mine

    def _checked_active(self, active: dict, *, resume=False) -> Tuple[str, bytes]:
        key_id = _record_id(_wrapped_record(active, legacy=True))
        version = self._version(key_id)
        dek = self._unwrap(active)
        if version is None:
            if self._require_version and "keyId" in active:
                raise DataKeyMissing("active data-key version is missing; restore the original wrapped record")
        elif dict(active, keyId=key_id) != version:
            if not resume or self._unwrap(version) != dek:
                raise DataKeyMissing("active and version data-key records disagree; complete rewrap or reconcile")
        return key_id, dek

    def _active_key(self) -> Tuple[str, bytes]:
        with self._lock:
            w = self._load()
            if w is None:
                w = self._create_first()
            return self._checked_active(w)

    def _key_for(self, key_id: str) -> bytes:
        with self._lock:
            w = self._load()
            if w is not None and _record_id(w) == key_id:
                return self._checked_active(w, resume=True)[1]
            w = self._version(key_id)
            if w is None:
                raise DataKeyMissing("ciphertext data-key version is missing")
            return self._unwrap(w)

    def active_key_id(self) -> str:
        w = self._load()
        if w is None:
            raise DataKeyMissing(f"index {self.index.name}: no active data key in the registry")
        return _record_id(_wrapped_record(w, legacy=True))

    # ---------------------------------------------------------------- values
    def _aad(self, field: str, key: str) -> bytes:
        return f"{self.index.name}\x1f{field}\x1f{key}".encode()

    def encrypt_doc(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        if not self.fields:
            return doc
        k = str(doc[self.index.key_field.name])
        kid, dek = self._active_key()
        aes = AESGCM(dek)
        out = dict(doc)
        for f in self.fields:
            v = out.get(f)
            if v is None or (isinstance(v, str) and v.startswith(ANY_PREFIX)):
                continue
            nonce = os.urandom(12)
            ct = aes.encrypt(nonce, json.dumps(v, default=str).encode(), self._aad(f, k))
            out[f] = f"{PREFIX2}{kid}:" + _b64u(nonce + ct)
        return out

    def decrypt_doc(self, doc: Dict[str, Any], key: Optional[str] = None) -> Dict[str, Any]:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        enc = [f for f in self.fields if key_id_of(doc.get(f)) is not None]
        if not enc:
            return doc
        k = str(key if key is not None else doc.get(self.index.key_field.name))
        out = dict(doc)
        keys = {}
        for f in enc:
            v = out[f]
            kid = key_id_of(v)
            if kid not in keys:
                keys[kid] = AESGCM(self._key_for(kid))
            body = v[len(PREFIX):] if v.startswith(PREFIX) else v[len(PREFIX2) + len(kid) + 1:]
            raw = _unb64u(body)
            out[f] = json.loads(keys[kid].decrypt(raw[:12], raw[12:], self._aad(f, k)).decode())
        return out

    def needs_reencrypt(self, doc: Dict[str, Any]) -> bool:
        active = self.active_key_id()
        return any(key_id_of(doc.get(f)) not in (None, active) for f in self.fields)

    def reencrypt_doc(self, doc: Dict[str, Any], key: Optional[str] = None) -> Dict[str, Any]:
        """Decrypt with whatever key wrote each value, encrypt with the active key."""
        plain = self.decrypt_doc(doc, key)
        if key is not None:
            plain = dict(plain, **{self.index.key_field.name: key})
        return self.encrypt_doc(plain)

    # ---------------------------------------------------------------- rotation
    def add_data_key(self) -> str:
        """Create a new data key, keep every existing one, and make the new one active.
        Requires externally serialized registry writers; returns the ID whose publication was confirmed."""
        import secrets
        with self._lock:
            current = self._load()
            if current is None:
                raise DataKeyMissing("no active data key; restore the original wrapped record before rotation")
            cur_id, old_dek = self._checked_active(current)
            if self._version(cur_id) is None:      # legacy only, where exact absence has been checked
                legacy = dict(current, keyId=cur_id)
                self._save_key(cur_id, legacy)
                self._verified_version(cur_id, legacy, old_dek)
            new_id = "k" + secrets.token_hex(6)
            if self._version(new_id) is not None:
                raise DataKeyMissing("new data-key ID already exists; retry under serialization")
            dek = os.urandom(32)
            mine = self._wrap(new_id, dek)
            self._save_key(new_id, mine)
            self._publish_key(new_id, mine, dek)
            return new_id

    def key_ids(self) -> List[str]:
        ids = set(self._load_keys())
        w = self._load()
        if w is not None:
            ids.add(_record_id(w))
        return sorted(ids)

    def retire_data_keys(self, keep: Sequence[str] = ()) -> List[str]:
        """Remove every key except the active one and `keep`. Only call this once no stored value
        can use those keys again. The Eventhouse registry does not allow this operation."""
        if not self._allow_retirement:
            from ._errors import PreviewFeatureNotAvailable
            raise PreviewFeatureNotAvailable("direct Eventhouse data-key retirement", 4,
                                             "Retirement requires enforceable write fencing.")
        active = self.active_key_id()
        gone = [i for i in self._load_keys() if i != active and i not in set(keep)]
        for i in gone:
            self._save_key(i, None)
        return gone

    def rewrap(self) -> None:
        """Re-wrap every data key with the current Key Vault key version (after rotating the Key
        Vault key). The data keys do not change, so stored values stay readable."""
        with self._lock:
            expected = self._expected_key_ids
            if self._require_version:
                if (not isinstance(expected, (list, tuple, set, frozenset)) or not expected
                        or any(not isinstance(i, str) or not _KEY_ID.fullmatch(i) for i in expected)
                        or len(set(expected)) != len(expected)):
                    raise DataKeyMissing("rewrap requires an authoritative expected key-ID inventory")
                expected = frozenset(expected)
            active = self._load()
            if active is None:
                raise DataKeyMissing("no active data key; restore the original wrapped record before rewrap")
            have = self._load_keys()
            if expected is not None and (have.keys() != expected or _record_id(active) not in expected):
                raise DataKeyMissing("wrapped key inventory does not match the expected IDs; reconcile backup and registry")
            for i, record in have.items():
                _wrapped_record(record, expected=i)
                if self._version(i) != record:
                    raise DataKeyMissing("wrapped data-key inventory changed during rewrap")
                self._unwrap(record)  # preflight all current records before any writes
            key_id, active_dek = self._checked_active(active, resume=True)
            if self._version(key_id) != have.get(key_id):
                raise DataKeyMissing("active data-key inventory changed during rewrap")
            have.setdefault(key_id, dict(active, keyId=key_id))
            replacements = {}
            for i, record in have.items():
                dek = active_dek if i == key_id else self._unwrap(record)
                new = self._wrap(i, dek)
                self._save_key(i, new)
                self._verified_version(i, new, dek)
                replacements[i] = new
            if self._load_keys() != replacements:
                raise DataKeyMissing("wrapped key inventory changed during rewrap; reconcile before retrying")
            self._publish_key(key_id, replacements[key_id], active_dek)

    rotate = rewrap  # backwards-compatible name (re-wrap only; see add_data_key for a new data key)
