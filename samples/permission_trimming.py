"""Each user sees only the documents they may read: permission fields and sensitivity labels. Runs offline.

With an Eventhouse the calls are the same: SearchClient(endpoint, "hr", ManagedIdentityCredential(), database="db")."""
import os
import sys

sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "src")]
from fabric_search import ClientAuthenticationError, SearchClient                                       # noqa: E402
from fabric_search.indexes import SearchableField, SearchIndex, SensitivityLabel, SimpleField           # noqa: E402

ALICE, BOB = "11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222"
FINANCE = "99999999-9999-9999-9999-999999999999"

index = SearchIndex(name="hr", sensitivity_label_field="label", fields=[
    SimpleField(name="id", type="Edm.String", key=True), SearchableField(name="text"),
    SimpleField(name="users", type="Collection(Edm.String)", filterable=True, permission_filter="userIds"),
    SimpleField(name="groups", type="Collection(Edm.String)", filterable=True, permission_filter="groupIds"),
    SimpleField(name="label", type="Edm.String", filterable=True)])
client = SearchClient.from_documents(index, [
    {"id": "handbook", "text": "holiday policy", "users": ["all"], "groups": []},
    {"id": "review", "text": "holiday review of Alice", "users": [ALICE], "groups": []},
    {"id": "salaries", "text": "holiday pay bands", "users": [], "groups": [FINANCE], "label": "confidential"}],
    sensitivity_labels=[SensitivityLabel(label_id="confidential", allowed_principals=[FINANCE])])


def visible(**user):
    return sorted(doc["id"] for doc in client.search("holiday", **user))


alice, bob, nobody = visible(user_id=ALICE, group_ids=[FINANCE]), visible(user_id=BOB, group_ids=[]), visible()
print("Alice:", alice)
print("Bob:", bob)
print("no user:", nobody)
assert (alice, bob, nobody) == (["handbook", "review", "salaries"], ["handbook"], ["handbook"])
try:
    visible(user_id=None)
except ClientAuthenticationError as error:
    print("empty user:", error)                 # refused; never a search as the application
else:
    raise AssertionError("a missing user must be refused")
