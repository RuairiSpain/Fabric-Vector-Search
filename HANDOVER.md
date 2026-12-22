# Handover

State on 22 December 2026, at version 1.0.0b1. Delete finished items, and the file when it is empty.

## State

- The consolidation into one package is merged (pull requests 7, 8 and 9), and the Rust kernels are removed (18). CI passed
  on `main` at `d6c6bbb`, including Spark and the installed wheel on Python 3.10 to 3.13.
- `.github/workflows/pages.yml` publishes the website from `main`. It says in several places that nothing has run on live
  Fabric.
- There is no published release and no tag.
- **Nothing has run against a live Eventhouse, Fabric workspace or Foundry project.** The unit tests use a simulated
  Eventhouse that records KQL and imitates part of its behaviour. It does not check that a real Eventhouse accepts the
  KQL. Expect the first live run to find problems.

## Next: test on live Fabric

Use a separate test workspace. In this order:

1. **Build.** Run [`samples/live_fabric_step1.py`](samples/live_fabric_step1.py) in a Fabric notebook. It uses
   `create_index_from_table` and `build_index` on a small Lakehouse table, then changes and deletes rows and builds
   again. Check the counts, that only changed text is embedded, and that searches work during the swap.
2. **Search.** Keyword, vector, hybrid, filters, facets and paging. Compare approximate with exact search using
   `filtered_recall`.
3. **Agent mode.** Two users with different permissions, `user_id=`, and groups from Microsoft Graph.
4. **User mode.** The same users with `user_token=` and `user_assertion=`. An expired token must fail.
5. **Row-level security.** Run `enable_row_level_security`, then query the database outside the SDK as each user. They
   must see only their documents and no vector index table. Build again and repeat.
6. **Foundry.** `samples/foundry_hosted_agent`, called through your own app. It was run against the real agent server
   library with a stand-in for the search, not in Foundry.
7. **Private network.** The steps of `docs/search/08-private-network.md`.
8. **Latency.** `tools/latency_bench.py`. The figures in `docs/search/11-performance.md` come from a model.

Then correct every statement that nothing has run on live Fabric (`git grep -n -i "live"` finds them in the README, the
guides, `website/conf.py` and the landing page), and tag `v1.0.0b1`: CI publishes a GitHub pre-release with the wheel.

## The owner sets up

- Only the app's identity may call the agent (`docs/search/07-foundry-hosted-agent.md`).
- Microsoft Graph `User.Read.All` and `GroupMember.Read.All` for the agent, unless the app passes `group_ids=`.
- Workspace private link or IP firewall.
- After upgrading an existing protected index, run `enable_row_level_security` again.

## Known limits

- User mode compares every row the user may read, so it is slow on large indexes. Agent mode uses the vector index.
- Every build reads the whole source. Only the embeddings of unchanged text are reused.
- The accelerated OneLake shortcut in `docs/search/10-lakehouse.md` is a design that nobody has tried.
- The Lakehouse store without Spark needs a lock between writers that the package does not include
  (`docs/04-quickstart-lakehouse.md#without-spark`).
- More: `docs/search/12-feature-matrix.md#not-available`.

## Small clean-ups

- `LICENSE` still names "fabric_vecindex contributors". The owner decides on the wording.
