"""Tier 4: per-user trimming with userIds / groupIds fields, sensitivity labels and CMK.
Runs locally with a stand-in identity resolver; on Fabric use on_behalf_of=OnBehalfOf(...) and
pass the signed-in user's token as query_source_authorization (docs/15)."""
import os
import random
import sys

sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "python"),
                os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")]
from fabric_vecsearch.preview.documents import LocalEngine, SearchClient          # noqa: E402
from fabric_vecsearch.preview.documents.indexes.models import *                    # noqa: E402,F403

ALICE, BOB, FINANCE = "11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222", \
    "99999999-9999-9999-9999-999999999999"
index = SearchIndex(name="hr", permission_filter_option="enabled", fabric_sensitivity_label_field="label", fields=[
    SimpleField(name="id", type="Edm.String", key=True, filterable=True), SearchableField(name="text"),
    SimpleField(name="userIds", type="Collection(Edm.String)", filterable=True, permission_filter="userIds"),
    SimpleField(name="groupIds", type="Collection(Edm.String)", filterable=True, permission_filter="groupIds"),
    SimpleField(name="label", type="Edm.String", filterable=True),
    SearchField(name="vec", type="Collection(Edm.Single)", vector_search_dimensions=4, vector_search_profile_name="p")],
    vector_search=VectorSearch(profiles=[VectorSearchProfile(name="p", algorithm_configuration_name="a")],
                               algorithms=[HnswAlgorithmConfiguration(name="a")]))
docs = [{"id": "handbook", "text": "holiday policy", "userIds": ["all"], "groupIds": []},
        {"id": "alice-review", "text": "holiday review alice", "userIds": [ALICE], "groupIds": []},
        {"id": "salaries", "text": "holiday pay bands", "userIds": [], "groupIds": [FINANCE], "label": "confidential"}]
for d in docs:
    d["vec"] = [random.random() for _ in range(4)]
directory = {"token-alice": (ALICE, [FINANCE]), "token-bob": (BOB, [])}     # stands in for Microsoft Graph
client = SearchClient("memory://", "hr", None, fabric_engine=LocalEngine(index, docs),
                      fabric_identity_resolver=lambda tok: directory[tok],
                      fabric_sensitivity_labels=[FabricSensitivityLabel(label_id="confidential",
                                                                        allowed_principals=[FINANCE])])
for who in ("token-alice", "token-bob", None):
    print(who, "->", [d["id"] for d in client.search("holiday", query_source_authorization=who)])
# token-alice -> handbook, alice-review, salaries ; token-bob -> handbook ; None -> handbook (deny by default)
