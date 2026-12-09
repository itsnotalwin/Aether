# workflows — CONTEXT

Manual, bounded engineering CI for AETHER; not a training farm. The existing workflow filename is retained for continuity. Select M003, M004 or M005 on a ref containing that generation's model directory and offline unittest suite. M004/M005 paths and test/dependency conventions are provisional until their source is available. Only M003 has a known two-step fixture adapter; other fixture requests fail closed.

Read-only token, CPU dependencies, 20-minute job cap, single concurrency group, no automatic trigger, corpus download command or artifact upload. Review each new generation's tests for offline behavior and checkpoint privacy before dispatch. Manual dispatch requires the workflow on main; no merge of research branches is implied. No CI result is scientific training evidence.
