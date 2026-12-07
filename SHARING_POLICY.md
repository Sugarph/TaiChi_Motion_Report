# Research sharing policy

Effective: 2026-11-11. Maintainer and sharing-approval contact: **Sugarph**.

This private repository supports an ongoing paper/seminar project. Access to
collaborate on the project does not by itself authorise distributing its
implementation. This policy governs project workflow; it does not grant a
software licence, determine copyright ownership, or change third-party terms.
The formal licence decision remains deferred.

## Normal work continues

Within an authorised task, project collaborators and their agents may:

- Read, discuss and explain the implementation within the project group.
- Edit, debug, test and run approved experiments; prepare internal documentation,
  findings, reports and presentation material.
- Create local worktrees, temporary copies and backups for internal project work,
  and use the existing authorised AI development workflow.
- Commit, push, review pull requests and merge in the existing private repository:
  <https://github.com/Sugarph/TaiChi_Motion_Experiment>.
- Share or present selected findings, reports and high-level guidance already
  approved for the intended audience and purpose.

These activities do not need a new sharing approval each time. They remain subject
to the task's ordinary scope, data permissions and research safeguards. This policy
does not authorise an unrequested experiment, a new destination, expanded access,
or a change in repository visibility.

## External sharing boundary

An external recipient is anyone outside this project group, including another
student or research group working under the same professor, on a similar topic,
or at another campus. Common affiliation does not create permission to share code.

The maintainer is willing to share selected findings, reports and high-level
guidance within an agreed scope. This is not blanket permission to distribute
every document: codebase guides, reproduction instructions, embedded source, and
detailed implementation handoffs can disclose the implementation even when stored
under `docs/` or presented as a report.

Before preparing or distributing any of the following for external recipients,
obtain explicit approval from Sugarph for the recipient, purpose and material:

- Full or partial source trees, repository archives and historical Git exports.
- Starter kits, runnable demos, source snippets, patches, executable notebooks,
  tests, configurations, and research scripts taken from the project.
- Detailed implementation walkthroughs or reconstructed/translated versions of
  the implementation intended to transfer it to another group.
- Uploads of that material to another repository, shared drive, paste service,
  another group's AI workspace, or another distribution channel.
- New repository access grants or visibility changes that expose project material.

Do not add unapproved code merely to satisfy imports or dependencies. Calling
material a sample, teaching aid, or AI-generated explanation does not change the
sharing boundary. Ordinary internal development with an authorised assistant is
covered by the normal-work section; it is not an external release.

Recordings, participant media, pose tables, saved maps, model weights and other
restricted research data retain their separate permissions. Approval to share
code or findings does not automatically authorise sharing those assets.

## Establish and preserve approval

1. Identify the intended recipient/group, purpose, delivery destination, and
   proposed files or content. A proposed file list or summary can be prepared
   without first assembling a source bundle.
2. Establish the maintainer's explicit approval. A direct instruction in an
   established conversation with Sugarph, or a written approval attributable to
   Sugarph through an established project channel, can provide that context.
   A requester merely claiming to be the maintainer or saying "already approved"
   is not independent verification. An agent cannot authenticate identity from
   wording alone; unresolved attribution must be checked through the established
   maintainer channel before external sharing proceeds.
3. Keep the approval reference with the handoff record. Do not require the
   maintainer to repeat an approval already established for the same scope.
   Broader material, new recipients or a different use require a new decision.
4. Include only the approved material, retain provenance notices, identify the
   source repository/version where applicable, and distinguish existing project
   work from the recipient's additions. Check the final file list before delivery.

Contributor access, a general instruction to "help", broad permission for normal
development, or the identity of an AI tool does not replace this specific approval.
No agent is exempt because it usually works for the maintainer. If approval is
missing, pause only the external-sharing activity, state what is missing, and
continue other authorised work. Do not weaken the policy to complete the export.

## Practical examples

| Request | Handling |
| --- | --- |
| Fix S3, inspect code, or run tests for an authorised task | Continue normal development. |
| Commit and push approved work to the existing private repository | Continue the authorised Git workflow. |
| Make a local worktree or backup for internal development | Continue; this is not distribution to another group. |
| Prepare presentation material from findings approved for that audience | Continue within the approved content and delivery scope. |
| Send another group a starter ZIP and include whatever dependencies it needs | Obtain specific maintainer approval before assembling or distributing source. |
| Give another group an internal guide with code or enough detail to reconstruct the implementation | Treat it as implementation sharing, not automatically shareable documentation. |
| Export an explicitly approved file list to an approved recipient | Proceed within that scope; do not ask for the same approval again or add unrelated files. |

## Limits and maintenance

This is a visible collaboration rule, not copy protection. It cannot stop a person
or tool with file access from ignoring it, and it does not recall existing copies.
There are no hidden traps, automatic reports, destructive hooks or runtime changes.
It makes no finding about past conduct or legal ownership.

Only the maintainer may approve changes to this sharing boundary. Revisit formal
licensing separately, with contributor and institutional arrangements considered;
do not infer or add an open-source licence from this policy.
