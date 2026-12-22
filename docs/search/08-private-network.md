# 8. Restricting the Eventhouse to your Foundry project

The goal: only your Foundry agent, acting as itself or as its user, can query the Eventhouse.

## What Fabric can and cannot enforce

| Question | Answer |
|---|---|
| Can only my network connect? | Yes, with a workspace private link or the workspace IP firewall |
| Can only my agent identity, or named users, query? | Yes, with permissions on the KQL database |
| Can each user see only their own documents? | Yes, with [row-level security](06-identity-and-security.md#row-level-security) |
| Can I allow this Foundry *project* and no other? | Not directly. Fabric checks networks and identities; it does not know Foundry projects. Give the project its own network and its agent its own identity |
| Can I refuse calls that do not come from this SDK? | No. An Eventhouse sees a token and a query, not the program that sent them |

The last row matters most in delegated mode. A user with *Viewer* can use any KQL tool that reaches the Eventhouse. To
prevent that, either keep users out of the database (agent mode, where users have no access), or accept it and rely on
row-level security, which gives the same documents in every tool. A private link also stops users outside your network.

**Recommended:** agent mode, no user access to the database, row-level security on, and one of the network
restrictions below.

## Identities

1. Give the **agent identity** *Viewer* on the one KQL database. Share the item with it, or run the command below as a
   database admin. With a workspace private link only the command works, because Fabric does not support item sharing there.

   ```kusto
   .add database VectorsDB viewers ('aadapp=<application id of the agent identity>;<tenant id>')
   ```

2. Give the identity of the **build job** *Admin* on the database.
3. Remove everybody else: workspace Admins, Members and Contributors are administrators of its databases. Put the
   Eventhouse in a workspace of its own with few members.
4. Call `enable_row_level_security("docs", full_access_ids=[agent id, build id])`. It applies to administrators too.

## Network: workspace private link

With a private endpoint in your virtual network and public access denied, the workspace is reachable only from that
network.

1. **Foundry.** Hosted agents reach your network through virtual network injection. It has to be configured when the
   Foundry account is created, and cannot be added later. The agent subnet belongs to one Foundry account.
2. **Fabric.** Create the workspace private link service, a private endpoint in the same (or a peered) network, and its
   private DNS zones linked to the network of the agent subnet.
3. **Check** from the agent container that the host name of the query URI resolves to a private address. Pass that same
   host to `trust_kusto_hosts` and to the client. Microsoft documents the private host names for the Fabric API,
   OneLake and warehouses, not for Eventhouse query URIs, so confirm the name in the portal of your workspace.
4. **Deny** public access to the workspace, and check that a query from outside fails.

Azure OpenAI and Key Vault need private endpoints too if their public access is off, and Microsoft Graph and Microsoft
Entra ID need outbound access.

| Limit (December 2026) | Effect |
|---|---|
| F capacities only, no trial and no Premium P | |
| Items cannot be shared, and existing shares stop working | grant database roles with `.add database` |
| The workspace cannot contain Power BI semantic models | keep reports in another workspace |
| The workspace cannot be in a deployment pipeline | release with Git integration or the REST API |
| Private endpoints with addresses in `192.168.0.0/24` can be unreachable from hosted agents | use another address range |
| Eventstream, Azure Event Hubs and queued ingestion from OneLake do not work with the Eventhouse | `build_index` writes through the query endpoint and does not use them |
| Workspace monitoring is not available | |

## Network: IP firewall

The workspace IP firewall allows public addresses you list, supports Eventhouses, and works on every capacity. Send the
traffic of the agent through a NAT gateway with a fixed address and allow that address and the one of the build job.
This is simpler than a private link, but the traffic uses public endpoints, and everything behind the same address is
allowed. At most 256 rules; private address ranges cannot be listed.

## References

[Workspace private links](https://learn.microsoft.com/en-us/fabric/security/security-workspace-level-private-links-support),
[workspace IP firewall](https://learn.microsoft.com/en-us/fabric/security/security-workspace-level-firewall-overview),
[private networking for Foundry agents](https://learn.microsoft.com/en-us/azure/foundry/agents/how-to/virtual-networks),
[database roles](https://learn.microsoft.com/en-us/kusto/management/manage-database-security-roles?view=microsoft-fabric),
[row-level security policy](https://learn.microsoft.com/en-us/kusto/management/row-level-security-policy?view=microsoft-fabric).
These steps follow the documentation and have not been tested on a live tenant.
