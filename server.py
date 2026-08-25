import copy
import hashlib
import json

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()

SAFE_INT = 9007199254740991

DAG = [
    "verify_data",
    "prepare",
    "train",
    "evaluate",
    "register",
    "publish",
]

STATUSES = {
    "started",
    "succeeded",
    "retryable_failed",
    "terminal_failed",
}

EVENT_KEYS = {
    "eventId",
    "revision",
    "node",
    "attempt",
    "status",
    "key",
    "artifactDigest",
    "receiptId",
}

REQUIRED_INPUTS = [
    "generation",
    "checksum",
    "canonicalData",
    "prepareCode",
    "prepareConfig",
    "trainCode",
    "trainConfig",
    "runtime",
    "evaluateCode",
    "evaluateConfig",
    "schemaDigest",
    "publishConfig",
]

SESSIONS = {}


# ============================================================
# UTILITIES
# ============================================================

def compact(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def sha256_json(values):
    return hashlib.sha256(
        compact(values).encode("utf-8")
    ).hexdigest()


def nonempty_string(value):
    return isinstance(value, str) and len(value) > 0


def positive_safe_int(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 < value <= SAFE_INT
    )


def err(code):
    return JSONResponse(
        {"error": code},
        status_code=409,
    )


# ============================================================
# SESSION
# ============================================================

def blank_session():
    return {
        "revision": None,
        "inputs": None,
        "inputFingerprint": None,

        # State belonging to current revision.
        "nodes": {
            node: {
                "status": None,
                "attempt": None,
                "key": None,
                "artifactDigest": None,
                "eventId": None,
            }
            for node in DAG
        },

        # Immutable successful content-addressed evidence.
        "cache": {},

        # Only accepted events are recorded.
        "eventIds": {},
    }


def start_revision(state, revision, inputs):
    state["revision"] = revision
    state["inputs"] = copy.deepcopy(inputs)
    state["inputFingerprint"] = compact(inputs)

    state["nodes"] = {
        node: {
            "status": None,
            "attempt": None,
            "key": None,
            "artifactDigest": None,
            "eventId": None,
        }
        for node in DAG
    }


# ============================================================
# REQUEST VALIDATION
# ============================================================

def valid_request(body):
    if not isinstance(body, dict):
        return False

    if not {
        "session",
        "revision",
        "inputs",
        "events",
    }.issubset(body.keys()):
        return False

    if not nonempty_string(body["session"]):
        return False

    if not positive_safe_int(body["revision"]):
        return False

    inputs = body["inputs"]

    if not isinstance(inputs, dict):
        return False

    for name in REQUIRED_INPUTS:
        if not nonempty_string(inputs.get(name)):
            return False

    if not isinstance(body["events"], list):
        return False

    return True


def valid_event_container(event):
    if not isinstance(event, dict):
        return False

    return set(event.keys()) == EVENT_KEYS


# ============================================================
# DAG DEPENDENCIES
# ============================================================

def parent_of(node):
    i = DAG.index(node)

    if i == 0:
        return None

    return DAG[i - 1]


def parent_artifact(state, node):
    parent = parent_of(node)

    if parent is None:
        return None

    pstate = state["nodes"][parent]

    if pstate["status"] != "succeeded":
        return None

    return pstate["artifactDigest"]


# ============================================================
# CACHE KEY
# ============================================================

def compute_key(state, node):
    inputs = state["inputs"]
    parent_digest = parent_artifact(
        state,
        node,
    )

    if node == "verify_data":
        values = [
            inputs["generation"],
            inputs["checksum"],
        ]

    elif node == "prepare":
        values = [
            inputs["canonicalData"],
            inputs["prepareCode"],
            inputs["prepareConfig"],
        ]

    elif node == "train":
        values = [
            parent_digest,
            inputs["trainCode"],
            inputs["trainConfig"],
            inputs["runtime"],
        ]

    elif node == "evaluate":
        values = [
            parent_digest,
            inputs["canonicalData"],
            inputs["evaluateCode"],
            inputs["evaluateConfig"],
        ]

    elif node == "register":
        values = [
            parent_digest,
            inputs["schemaDigest"],
        ]

    elif node == "publish":
        values = [
            parent_digest,
            inputs["publishConfig"],
        ]

    else:
        return None

    # Downstream nodes do not have a key until their parent
    # has a reusable artifact.
    if any(v is None for v in values):
        return None

    return sha256_json(values)


# ============================================================
# DEPENDENCY DIGEST OUTPUT
# ============================================================

def dependency_object(
    state,
    node,
    key,
):
    inputs = state["inputs"]
    p = parent_artifact(state, node)

    if node == "verify_data":
        result = {
            "generation": inputs["generation"],
            "checksum": inputs["checksum"],
        }

    elif node == "prepare":
        result = {
            "canonicalData": inputs["canonicalData"],
            "prepareCode": inputs["prepareCode"],
            "prepareConfig": inputs["prepareConfig"],
        }

    elif node == "train":
        result = {
            "prepareArtifact": p,
            "trainCode": inputs["trainCode"],
            "trainConfig": inputs["trainConfig"],
            "runtime": inputs["runtime"],
        }

    elif node == "evaluate":
        result = {
            "trainArtifact": p,
            "canonicalData": inputs["canonicalData"],
            "evaluateCode": inputs["evaluateCode"],
            "evaluateConfig": inputs["evaluateConfig"],
        }

    elif node == "register":
        result = {
            "evaluateArtifact": p,
            "schemaDigest": inputs["schemaDigest"],
        }

    else:
        result = {
            "registerArtifact": p,
            "publishConfig": inputs["publishConfig"],
        }

    result["cacheKey"] = key

    return result


# ============================================================
# CACHE REUSE
# ============================================================

def hydrate(state):
    """
    Cache reuse must follow the DAG.

    A child is considered only after its parent has become
    reusable.
    """

    for node in DAG:
        current = state["nodes"][node]

        # Don't overwrite an active state in this revision.
        if current["status"] in {
            "started",
            "retryable_failed",
            "terminal_failed",
        }:
            continue

        key = compute_key(
            state,
            node,
        )

        if key is None:
            continue

        cached = state["cache"].get(key)

        if cached is None:
            continue

        state["nodes"][node] = {
            "status": "succeeded",
            "attempt": None,
            "key": key,
            "artifactDigest": cached[
                "artifactDigest"
            ],
            "eventId": cached["eventId"],
        }


def save_success(
    state,
    node,
    key,
    artifact,
    event_id,
):
    existing = state["cache"].get(key)

    if existing is not None:
        return (
            existing["artifactDigest"]
            == artifact
        )

    state["cache"][key] = {
        "artifactDigest": artifact,
        "eventId": event_id,
    }

    state["nodes"][node] = {
        "status": "succeeded",
        "attempt": None,
        "key": key,
        "artifactDigest": artifact,
        "eventId": event_id,
    }

    return True


# ============================================================
# EVENT SEMANTICS
# ============================================================

def event_semantically_invalid(event):
    """
    These are ignored rather than HTTP conflicts.
    """

    if not positive_safe_int(
        event.get("attempt")
    ):
        return True

    if event.get("node") not in DAG:
        return True

    if event.get("status") not in STATUSES:
        return True

    if not isinstance(
        event.get("key"),
        str,
    ):
        return True

    if event["status"] == "succeeded":
        if not nonempty_string(
            event.get("artifactDigest")
        ):
            return True
    else:
        if event.get("artifactDigest") is not None:
            return True

    node = event["node"]

    if event["status"] == "succeeded":
        if node in {"register", "publish"}:
            expected = (
                "receipt:"
                + node
                + ":"
                + event["key"]
            )

            if event.get("receiptId") != expected:
                return True
        else:
            if event.get("receiptId") is not None:
                return True
    else:
        if event.get("receiptId") is not None:
            return True

    return False


def apply_event(
    state,
    event,
    accepted,
    ignored,
):
    event_id = event["eventId"]
    node = event["node"]

    # Wrong revision.
    if event["revision"] != state["revision"]:
        ignored.append(event_id)
        return None

    # Wrong node/status/etc.
    if event_semantically_invalid(event):
        ignored.append(event_id)
        return None

    # --------------------------------------------------------
    # Parent gate.
    # --------------------------------------------------------

    key = compute_key(
        state,
        node,
    )

    if key is None:
        ignored.append(event_id)
        return None

    # Wrong key.
    if event["key"] != key:
        ignored.append(event_id)
        return None

    current = state["nodes"][node]

    # --------------------------------------------------------
    # Immutable cache.
    # --------------------------------------------------------

    cached = state["cache"].get(key)

    if cached is not None:

        if event["status"] == "succeeded":
            if (
                event["artifactDigest"]
                != cached["artifactDigest"]
            ):
                return "EVIDENCE_CONFLICT"

            return "STATUS_CONFLICT"

        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # No state yet.
    # --------------------------------------------------------

    if current["status"] is None:

        # Only started(1) can create state.
        if (
            event["status"] == "started"
            and event["attempt"] == 1
        ):
            state["nodes"][node] = {
                "status": "started",
                "attempt": 1,
                "key": key,
                "artifactDigest": None,
                "eventId": event_id,
            }

            accepted.append(event_id)

            state["eventIds"][event_id] = (
                compact(event)
            )

            return None

        # Success/failure without initial start,
        # or attempt > 1.
        ignored.append(event_id)
        return None

    # --------------------------------------------------------
    # started(n)
    # --------------------------------------------------------

    if current["status"] == "started":
        n = current["attempt"]

        if event["attempt"] < n:
            ignored.append(event_id)
            return None

        if (
            event["attempt"] == n
            and event["status"] in {
                "succeeded",
                "retryable_failed",
                "terminal_failed",
            }
        ):
            if event["status"] == "succeeded":

                if not save_success(
                    state,
                    node,
                    key,
                    event["artifactDigest"],
                    event_id,
                ):
                    return "EVIDENCE_CONFLICT"

            else:
                state["nodes"][node] = {
                    "status": event["status"],
                    "attempt": n,
                    "key": key,
                    "artifactDigest": None,
                    "eventId": event_id,
                }

            accepted.append(event_id)

            state["eventIds"][event_id] = (
                compact(event)
            )

            return None

        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # retryable_failed(n)
    # --------------------------------------------------------

    if current["status"] == "retryable_failed":
        n = current["attempt"]

        if event["attempt"] < n:
            ignored.append(event_id)
            return None

        if (
            event["status"] == "started"
            and event["attempt"] == n + 1
        ):
            state["nodes"][node] = {
                "status": "started",
                "attempt": n + 1,
                "key": key,
                "artifactDigest": None,
                "eventId": event_id,
            }

            accepted.append(event_id)

            state["eventIds"][event_id] = (
                compact(event)
            )

            return None

        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # terminal_failed
    # --------------------------------------------------------

    if current["status"] == "terminal_failed":
        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # Defensive successful state.
    # --------------------------------------------------------

    if current["status"] == "succeeded":

        if event["status"] == "succeeded":
            if (
                event["artifactDigest"]
                != current["artifactDigest"]
            ):
                return "EVIDENCE_CONFLICT"

        return "STATUS_CONFLICT"

    ignored.append(event_id)
    return None


# ============================================================
# RESPONSE
# ============================================================

def make_node_response(
    state,
    node,
):
    parent = parent_of(node)

    # --------------------------------------------------------
    # Parent gate.
    # --------------------------------------------------------

    if parent is not None:
        pstate = state["nodes"][parent]

        if pstate["status"] == "terminal_failed":
            return {
                "node": node,
                "action": "block",
                "reasonCodes": [
                    "UPSTREAM_TERMINAL"
                ],
                "dependencyDigests":
                    dependency_object(
                        state,
                        node,
                        None,
                    ),
                "triggeringEventIds": (
                    [pstate["eventId"]]
                    if pstate["eventId"]
                    else []
                ),
            }

        if pstate["status"] != "succeeded":
            return {
                "node": node,
                "action": "block",
                "reasonCodes": [
                    "UPSTREAM_PENDING"
                ],
                "dependencyDigests":
                    dependency_object(
                        state,
                        node,
                        None,
                    ),
                "triggeringEventIds": (
                    [pstate["eventId"]]
                    if pstate["eventId"]
                    else []
                ),
            }

    key = compute_key(
        state,
        node,
    )

    deps = dependency_object(
        state,
        node,
        key,
    )

    current = state["nodes"][node]

    # Cache hit.
    if current["status"] == "succeeded":
        return {
            "node": node,
            "action": "reuse",
            "reasonCodes": [
                "CACHE_HIT"
            ],
            "dependencyDigests": deps,
            "triggeringEventIds": [
                current["eventId"]
            ],
        }

    # Running.
    if current["status"] == "started":
        return {
            "node": node,
            "action": "block",
            "reasonCodes": [
                "RUNNING"
            ],
            "dependencyDigests": deps,
            "triggeringEventIds": [
                current["eventId"]
            ],
        }

    # Retryable failure.
    if current["status"] == "retryable_failed":
        return {
            "node": node,
            "action": "rerun",
            "reasonCodes": [
                "RETRYABLE_FAILURE"
            ],
            "dependencyDigests": deps,
            "triggeringEventIds": [
                current["eventId"]
            ],
        }

    # Terminal failure.
    if current["status"] == "terminal_failed":
        return {
            "node": node,
            "action": "block",
            "reasonCodes": [
                "TERMINAL_FAILURE"
            ],
            "dependencyDigests": deps,
            "triggeringEventIds": [
                current["eventId"]
            ],
        }

    # Ready but no successful cache.
    return {
        "node": node,
        "action": "rerun",
        "reasonCodes": [
            "CACHE_MISS"
        ],
        "dependencyDigests": deps,
        "triggeringEventIds": [],
    }


# ============================================================
# ENDPOINT
# ============================================================

@app.post("/pipeline")
async def pipeline(request: Request):

    try:
        body = await request.json()
    except Exception:
        return err("INVALID_REQUEST")

    if not valid_request(body):
        return err("INVALID_REQUEST")

    session_name = body["session"]
    revision = body["revision"]
    inputs = body["inputs"]
    events = body["events"]

    # --------------------------------------------------------
    # Get isolated session.
    # --------------------------------------------------------

    if session_name in SESSIONS:
        original = SESSIONS[session_name]
    else:
        original = blank_session()

    # Atomic working copy.
    state = copy.deepcopy(original)

    # --------------------------------------------------------
    # Revision.
    # --------------------------------------------------------

    if state["revision"] is None:

        start_revision(
            state,
            revision,
            inputs,
        )

    elif revision < state["revision"]:

        # Older revision:
        # do not replace current state.
        # Its events will be ignored.
        pass

    elif revision > state["revision"]:

        # New revision:
        # inputs/current attempts reset,
        # successful cache retained.
        start_revision(
            state,
            revision,
            inputs,
        )

    else:

        # Same revision requires byte-for-byte-equivalent
        # compact JSON representation of complete inputs.
        if (
            compact(inputs)
            != state["inputFingerprint"]
        ):
            return err("REVISION_CONFLICT")

    # --------------------------------------------------------
    # Reuse immutable successful cache in DAG order.
    # --------------------------------------------------------

    hydrate(state)

    accepted = []
    ignored = []

    # --------------------------------------------------------
    # Validate event shapes BEFORE applying anything.
    # --------------------------------------------------------

    for event in events:
        if not valid_event_container(event):
            return err("INVALID_EVENT")

    # --------------------------------------------------------
    # Process input events in exact order.
    # --------------------------------------------------------

    for event in events:

        event_id = event.get("eventId")

        # eventId itself must be a non-empty string.
        if not nonempty_string(event_id):
            return err("INVALID_EVENT")

        # ----------------------------------------------------
        # Wrong revision is ignored and does not reserve ID.
        # ----------------------------------------------------

        if event.get("revision") != state["revision"]:
            ignored.append(event_id)
            continue

        # ----------------------------------------------------
        # Exact replay.
        # ----------------------------------------------------

        if event_id in state["eventIds"]:

            if (
                state["eventIds"][event_id]
                == compact(event)
            ):
                ignored.append(event_id)
                continue

            return err("EVENT_ID_CONFLICT")

        # ----------------------------------------------------
        # Semantic invalidity.
        # ----------------------------------------------------

        if event_semantically_invalid(event):
            ignored.append(event_id)
            continue

        # ----------------------------------------------------
        # Transition.
        # ----------------------------------------------------

        conflict = apply_event(
            state,
            event,
            accepted,
            ignored,
        )

        if conflict is not None:
            # Persistent session has NOT been modified.
            return err(conflict)

    # --------------------------------------------------------
    # Atomic commit.
    # --------------------------------------------------------

    SESSIONS[session_name] = state

    # --------------------------------------------------------
    # Readback.
    # --------------------------------------------------------

    nodes = [
        make_node_response(
            state,
            node,
        )
        for node in DAG
    ]

    return JSONResponse({
        "revision": state["revision"],
        "acceptedEventIds": accepted,
        "ignoredEventIds": ignored,
        "nodes": nodes,
    })
