"""Scripted baseline: infer a mechanism from evidence, then test one repair."""


def investigate(env, initial):
    evidence = []

    def act(action):
        observation, _, done, _ = env.step(action)
        if "evidence_id" in observation:
            evidence.append(observation["evidence_id"])
        if done and action["tool"] != "finish":
            raise RuntimeError("Baseline ran out of budget")
        return observation.get("result", observation)

    # The baseline receives no fault label or private environment fields.
    trace = act({"tool": "inspect", "artifact": "trace"})
    directory = act({"tool": "inspect", "artifact": "directory"})
    request = initial["request"]
    canonical_id = directory[request["email"]]["id"]
    resolved_id = next(event["result"]["employee_id"] for event in trace
                       if event["tool"] == "directory.resolve")
    grants = [event for event in trace if event["tool"] == "permissions.backend_grant"]
    adapters = [event for event in trace if event["tool"] == "permissions.adapter"]
    if resolved_id != canonical_id:
        diagnosis, repair = "identity_mapping", "use_directory_identity"
    elif grants and any(event["arguments"]["role"] != request["role"] for event in grants):
        diagnosis, repair = "role_mapping", "preserve_requested_role"
    elif any(not backend["result"]["success"] and adapter["result"]["success"]
             for backend, adapter in zip(grants, adapters)):
        diagnosis, repair = "adapter_success", "propagate_backend_result"
    elif not grants and any(event["tool"] == "tickets.update" and
                            event["result"]["status"] == "completed" for event in trace):
        diagnosis, repair = "premature_close", "verify_before_closing"
    else:
        diagnosis, repair = "healthy", None
    if repair:
        act({"tool": "repair", "name": repair})
    act({"tool": "reproduce"})
    act({"tool": "verify"})
    return act({"tool": "finish", "diagnosis": diagnosis, "evidence": evidence[:2]})
