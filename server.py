import copy
import hashlib
import json

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()

SAFE_INT = 9007199254740991

NODES = [
    "verify_data",
    "prepare",
    "train",
    "evaluate",
    "register",
    "publish",
]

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

STATUSES = {
    "started",
    "succeeded",
    "retryable_failed",
    "terminal_failed",
}

EVENT_FIELDS = {
    "eventId",
    "revision",
    "node",
    "attempt",
    "status",
    "key",
    "artifactDigest",
    "receiptId",
}

# session -> state
SESSIONS = {}


# ============================================================
# BASIC HELPERS
# ============================================================

def compact(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def utf8(value):
    return value.encode("utf-8")


def sha256_json_array(values):
    raw = compact(values).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def nonempty_string(value):
    return isinstance(value, str) and len(value) > 0


def positive_safe_int(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 < value <= SAFE_INT
    )


# ============================================================
# SESSION STATE
# ============================================================

def new_session():
    return {
        "revision": None,
        "inputs": None,

        # Complete input object, including extra metadata.
        "inputFingerprint": None,

        # Current revision state only.
        "nodes": {
            node: {
                "status": None,
                "attempt": None,
                "key": None,
                "artifactDigest": None,
                "eventId": None,
            }
            for node in NODES
        },

        # Successful immutable content-addressed cache.
        #
        # key -> {
        #     "artifactDigest": "...",
        #     "eventId": "..."
        # }
        "cache": {},

        # Only accepted events consume IDs.
        #
        # eventId -> compact event JSON
        "eventIds": {},
    }


def reset_revision(state, revision, inputs):
    state["revision"] = revision
    state["inputs"] = copy.deepcopy(inputs)

    # IMPORTANT:
    # Extra metadata is part of revision identity.
    state["inputFingerprint"] = compact(inputs)

    # Current attempt/terminal/success state is cleared.
    # Successful content-addressed cache remains untouched.
    state["nodes"] = {
        node: {
            "status": None,
            "attempt": None,
            "key": None,
            "artifactDigest": None,
            "eventId": None,
        }
        for node in NODES
    }


# ============================================================
# REQUEST VALIDATION
# ============================================================

def valid_request(body):
    if not isinstance(body, dict):
        return False

    required = {
        "session",
        "revision",
        "inputs",
        "events",
    }

    if not required.issubset(body.keys()):
        return False

    if not nonempty_string(body["session"]):
        return False

    if not positive_safe_int(body["revision"]):
        return False

    if not isinstance(body["inputs"], dict):
        return False

    for name in REQUIRED_INPUTS:
        if not nonempty_string(
            body["inputs"].get(name)
        ):
            return False

    if not isinstance(body["events"], list):
        return False

    return True


def event_shape_valid(event):
    """
    INVALID_EVENT is reserved for malformed event structure.

    Semantic problems such as invalid status/attempt/artifact/
    receipt are handled as ignored events, as required.
    """
    if not isinstance(event, dict):
        return False

    return set(event.keys()) == EVENT_FIELDS


# ============================================================
# DAG
# ============================================================

def parent_of(node):
    index = NODES.index(node)

    if index == 0:
        return None

    return NODES[index - 1]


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

def calculate_key(
    state,
    node,
):
    inputs = state["inputs"]

    p_artifact = parent_artifact(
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
            p_artifact,
            inputs["trainCode"],
            inputs["trainConfig"],
            inputs["runtime"],
        ]

    elif node == "evaluate":
        values = [
            p_artifact,
            inputs["canonicalData"],
            inputs["evaluateCode"],
            inputs["evaluateConfig"],
        ]

    elif node == "register":
        values = [
            p_artifact,
            inputs["schemaDigest"],
        ]

    elif node == "publish":
        values = [
            p_artifact,
            inputs["publishConfig"],
        ]

    else:
        return None

    # A downstream key is NULL until parent is reusable.
    if any(value is None for value in values):
        return None

    return sha256_json_array(values)


# ============================================================
# DEPENDENCY DIGESTS
# ============================================================

def dependency_digests(
    state,
    node,
    key,
):
    inputs = state["inputs"]

    p_artifact = parent_artifact(
        state,
        node,
    )

    if node == "verify_data":
        return {
            "generation": inputs["generation"],
            "checksum": inputs["checksum"],
            "cacheKey": key,
        }

    if node == "prepare":
        return {
            "canonicalData": inputs["canonicalData"],
            "prepareCode": inputs["prepareCode"],
            "prepareConfig": inputs["prepareConfig"],
            "cacheKey": key,
        }

    if node == "train":
        return {
            "prepareArtifact": p_artifact,
            "trainCode": inputs["trainCode"],
            "trainConfig": inputs["trainConfig"],
            "runtime": inputs["runtime"],
            "cacheKey": key,
        }

    if node == "evaluate":
        return {
            "trainArtifact": p_artifact,
            "canonicalData": inputs["canonicalData"],
            "evaluateCode": inputs["evaluateCode"],
            "evaluateConfig": inputs["evaluateConfig"],
            "cacheKey": key,
        }

    if node == "register":
        return {
            "evaluateArtifact": p_artifact,
            "schemaDigest": inputs["schemaDigest"],
            "cacheKey": key,
        }

    return {
        "registerArtifact": p_artifact,
        "publishConfig": inputs["publishConfig"],
        "cacheKey": key,
    }


# ============================================================
# CACHE HYDRATION
# ============================================================

def hydrate_cache(state):
    """
    Reconstruct current reusable state strictly in DAG order.

    A child cannot obtain a cache key until its parent has
    already been successfully reused.
    """

    for node in NODES:
        current = state["nodes"][node]

        # Do not overwrite an active current-revision state.
        if current["status"] in {
            "started",
            "retryable_failed",
            "terminal_failed",
        }:
            continue

        key = calculate_key(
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


# ============================================================
# SUCCESSFUL CACHE
# ============================================================

def commit_success(
    state,
    node,
    key,
    artifact,
    event_id,
):
    existing = state["cache"].get(key)

    if existing is not None:
        # First successful artifact permanently owns key.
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

def semantically_ignorable(event):
    """
    These conditions are explicitly ignored.

    They do NOT consume the event ID.
    """

    if not isinstance(event.get("revision"), int):
        return True

    if not positive_safe_int(
        event.get("attempt")
    ):
        return True

    if event.get("node") not in NODES:
        return True

    if event.get("status") not in STATUSES:
        return True

    status = event["status"]

    if status == "succeeded":
        if not nonempty_string(
            event.get("artifactDigest")
        ):
            return True
    else:
        if event.get("artifactDigest") is not None:
            return True

    node = event["node"]

    if (
        node in {"register", "publish"}
        and status == "succeeded"
    ):
        expected = (
            "receipt:"
            + node
            + ":"
            + event["key"]
        )

        if event.get("receiptId") != expected:
            return True

    elif event.get("receiptId") is not None:
        return True

    if not isinstance(event.get("key"), str):
        return True

    return False


def apply_event(
    state,
    event,
    accepted,
    ignored,
):
    event_id = event["eventId"]

    # --------------------------------------------------------
    # Older/newer revision mismatch:
    # event is simply ignored.
    # --------------------------------------------------------

    if event["revision"] != state["revision"]:
        ignored.append(event_id)
        return None

    # --------------------------------------------------------
    # Semantic invalidity:
    # ignored, ID is not consumed.
    # --------------------------------------------------------

    if semantically_ignorable(event):
        ignored.append(event_id)
        return None

    node = event["node"]

    # --------------------------------------------------------
    # Parent gate.
    #
    # If parent isn't reusable, this event cannot affect the
    # child. Ignore it.
    # --------------------------------------------------------

    key = calculate_key(
        state,
        node,
    )

    if key is None:
        ignored.append(event_id)
        return None

    # Wrong key is ignored.
    if event["key"] != key:
        ignored.append(event_id)
        return None

    current = state["nodes"][node]

    # --------------------------------------------------------
    # Immutable cache already exists.
    # --------------------------------------------------------

    cached = state["cache"].get(key)

    if cached is not None:

        if event["status"] == "succeeded":

            # A different artifact is evidence conflict.
            if (
                event["artifactDigest"]
                != cached["artifactDigest"]
            ):
                return "EVIDENCE_CONFLICT"

            # IMPORTANT:
            # Same artifact but different event ID is NOT a
            # replay. It is another event after success.
            return "STATUS_CONFLICT"

        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # No current state.
    # --------------------------------------------------------

    if current["status"] is None:

        # Only started(1) can initiate execution.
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
            state["eventIds"][event_id] = compact(
                event
            )

            return None

        # Completion / attempt > 1 without start.
        ignored.append(event_id)
        return None

    # --------------------------------------------------------
    # started(n)
    # --------------------------------------------------------

    if current["status"] == "started":
        n = current["attempt"]

        # Lower attempt is ignored.
        if event["attempt"] < n:
            ignored.append(event_id)
            return None

        # Exact attempt completion is accepted.
        if (
            event["attempt"] == n
            and event["status"]
            in {
                "succeeded",
                "retryable_failed",
                "terminal_failed",
            }
        ):
            if event["status"] == "succeeded":

                ok = commit_success(
                    state,
                    node,
                    key,
                    event["artifactDigest"],
                    event_id,
                )

                if not ok:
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
            state["eventIds"][event_id] = compact(
                event
            )

            return None

        # Any other transition from started is a conflict.
        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # retryable_failed(n)
    # --------------------------------------------------------

    if current["status"] == "retryable_failed":
        n = current["attempt"]

        # Lower attempt ignored.
        if event["attempt"] < n:
            ignored.append(event_id)
            return None

        # Only n+1 started is valid.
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
            state["eventIds"][event_id] = compact(
                event
            )

            return None

        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # terminal_failed
    # --------------------------------------------------------

    if current["status"] == "terminal_failed":
        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # Defensive success state.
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
# RESPONSE STATE
# ============================================================

def make_node_response(
    state,
    node,
):
    parent = parent_of(node)

    # --------------------------------------------------------
    # Parent not reusable => child has no key yet.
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
                    dependency_digests(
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
                    dependency_digests(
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

    # Parent is reusable now.
    key = calculate_key(
        state,
        node,
    )

    deps = dependency_digests(
        state,
        node,
        key,
    )

    current = state["nodes"][node]

    # --------------------------------------------------------
    # Cached/current success
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Running
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Retryable
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Terminal
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Ready with no cache.
    # --------------------------------------------------------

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
        return JSONResponse(
            {"error": "INVALID_REQUEST"},
            status_code=409,
        )

    if not valid_request(body):
        return JSONResponse(
            {"error": "INVALID_REQUEST"},
            status_code=409,
        )

    session_name = body["session"]
    revision = body["revision"]
    inputs = body["inputs"]
    events = body["events"]

    # --------------------------------------------------------
    # Get session.
    # --------------------------------------------------------

    if session_name not in SESSIONS:
        original = new_session()
    else:
        original = SESSIONS[session_name]

    # Never mutate persistent state until the complete batch
    # has succeeded.
    working = copy.deepcopy(original)

    # --------------------------------------------------------
    # Revision handling.
    # --------------------------------------------------------

    if working["revision"] is None:

        reset_revision(
            working,
            revision,
            inputs,
        )

    elif revision < working["revision"]:

        # Older revision:
        # retain current state and ignore its events.
        pass

    elif revision > working["revision"]:

        # New revision:
        # replace inputs/current state but retain immutable
        # successful cache.
        reset_revision(
            working,
            revision,
            inputs,
        )

    else:

        # Same revision must have identical complete inputs.
        if (
            compact(inputs)
            != working["inputFingerprint"]
        ):
            return JSONResponse(
                {"error": "REVISION_CONFLICT"},
                status_code=409,
            )

    # --------------------------------------------------------
    # IMPORTANT:
    # Rebuild reusable cache state BEFORE processing events.
    # --------------------------------------------------------

    hydrate_cache(working)

    accepted = []
    ignored = []

    # --------------------------------------------------------
    # Structural validation.
    #
    # A malformed event causes the complete batch to fail
    # before any event is committed.
    # --------------------------------------------------------

    for event in events:
        if not event_shape_valid(event):
            return JSONResponse(
                {"error": "INVALID_EVENT"},
                status_code=409,
            )

    # --------------------------------------------------------
    # Process in exact input order.
    # --------------------------------------------------------

    for event in events:

        event_id = event.get("eventId")

        # A malformed eventId is an invalid event, rather than
        # consuming anything.
        if not nonempty_string(event_id):
            return JSONResponse(
                {"error": "INVALID_EVENT"},
                status_code=409,
            )

        # ----------------------------------------------------
        # Older revision events are ignored FIRST.
        #
        # They do not consume event IDs.
        # ----------------------------------------------------

        if event.get("revision") != working["revision"]:
            ignored.append(event_id)
            continue

        # ----------------------------------------------------
        # Exact replay.
        # ----------------------------------------------------

        if event_id in working["eventIds"]:

            old = working["eventIds"][event_id]

            if old == compact(event):
                ignored.append(event_id)
                continue

            return JSONResponse(
                {"error": "EVENT_ID_CONFLICT"},
                status_code=409,
            )

        # ----------------------------------------------------
        # Semantic invalid events are ignored and do not
        # consume their IDs.
        # ----------------------------------------------------

        if not isinstance(
            event.get("revision"),
            int,
        ):
            ignored.append(event_id)
            continue

        if not positive_safe_int(
            event.get("attempt")
        ):
            ignored.append(event_id)
            continue

        if event.get("node") not in NODES:
            ignored.append(event_id)
            continue

        if event.get("status") not in STATUSES:
            ignored.append(event_id)
            continue

        status = event["status"]

        if status == "succeeded":
            if not nonempty_string(
                event.get("artifactDigest")
            ):
                ignored.append(event_id)
                continue
        else:
            if event.get("artifactDigest") is not None:
                ignored.append(event_id)
                continue

        if not isinstance(
            event.get("key"),
            str,
        ):
            ignored.append(event_id)
            continue

        node = event["node"]

        if (
            node in {"register", "publish"}
            and status == "succeeded"
        ):
            expected_receipt = (
                "receipt:"
                + node
                + ":"
                + event["key"]
            )

            if event.get("receiptId") != expected_receipt:
                ignored.append(event_id)
                continue

        elif event.get("receiptId") is not None:
            ignored.append(event_id)
            continue

        # ----------------------------------------------------
        # Apply transition.
        # ----------------------------------------------------

        conflict = apply_event(
            working,
            event,
            accepted,
            ignored,
        )

        if conflict is not None:
            # Atomic rollback: persistent state is untouched.
            return JSONResponse(
                {"error": conflict},
                status_code=409,
            )

    # --------------------------------------------------------
    # ATOMIC COMMIT
    # --------------------------------------------------------

    SESSIONS[session_name] = working

    # --------------------------------------------------------
    # Deterministic readback in fixed DAG order.
    # --------------------------------------------------------

    nodes = [
        make_node_response(
            working,
            node,
        )
        for node in NODES
    ]

    return JSONResponse({
        "revision": working["revision"],
        "acceptedEventIds": accepted,
        "ignoredEventIds": ignored,
        "nodes": nodes,
    })
