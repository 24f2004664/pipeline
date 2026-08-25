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

INPUT_NAMES = [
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

NODE_EVENT_IDS = {
    node: []
    for node in NODES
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

STATUSES = {
    "started",
    "succeeded",
    "retryable_failed",
    "terminal_failed",
}

SESSIONS = {}


def utf8(s):
    return s.encode("utf-8")


def compact(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def digest_array(values):
    raw = compact(values).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def valid_string(value):
    return isinstance(value, str) and len(value) > 0


def valid_safe_positive(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 < value <= SAFE_INT
    )


def valid_safe_nonnegative(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= SAFE_INT
    )


def make_session():
    return {
        "revision": None,
        "inputs": None,
        "inputFingerprint": None,

        # Current revision state.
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

        # Successful immutable cache.
        #
        # key -> {
        #   artifactDigest,
        #   eventId
        # }
        "cache": {},

        # eventId -> canonical event JSON
        "events": {},
    }


def get_session(session):
    if session not in SESSIONS:
        SESSIONS[session] = make_session()

    return SESSIONS[session]


def validate_request_shape(body):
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

    if not valid_string(body["session"]):
        return False

    if not valid_safe_positive(body["revision"]):
        return False

    inputs = body["inputs"]

    if not isinstance(inputs, dict):
        return False

    for name in INPUT_NAMES:
        if not valid_string(inputs.get(name)):
            return False

    if not isinstance(body["events"], list):
        return False

    return True


def validate_event_shape(event):
    if not isinstance(event, dict):
        return False

    if set(event.keys()) != EVENT_FIELDS:
        return False

    if not valid_string(event["eventId"]):
        return False

    if not valid_safe_positive(event["revision"]):
        return False

    if not valid_string(event["node"]):
        return False

    if event["node"] not in NODES:
        return False

    if not valid_safe_positive(event["attempt"]):
        return False

    if event["status"] not in STATUSES:
        return False

    if not valid_string(event["key"]):
        return False

    status = event["status"]

    if status == "succeeded":
        if not valid_string(event["artifactDigest"]):
            return False
    else:
        if event["artifactDigest"] is not None:
            return False

    if (
        event["node"] in {"register", "publish"}
        and status == "succeeded"
    ):
        expected = (
            "receipt:"
            + event["node"]
            + ":"
            + event["key"]
        )

        if event["receiptId"] != expected:
            return False
    else:
        if event["receiptId"] is not None:
            return False

    return True


def node_dependencies(node):
    index = NODES.index(node)

    if index == 0:
        return []

    return [NODES[index - 1]]


def node_key(inputs, node, parent_artifact=None):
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
            parent_artifact,
            inputs["trainCode"],
            inputs["trainConfig"],
            inputs["runtime"],
        ]

    elif node == "evaluate":
        values = [
            parent_artifact,
            inputs["canonicalData"],
            inputs["evaluateCode"],
            inputs["evaluateConfig"],
        ]

    elif node == "register":
        values = [
            parent_artifact,
            inputs["schemaDigest"],
        ]

    elif node == "publish":
        values = [
            parent_artifact,
            inputs["publishConfig"],
        ]

    else:
        return None

    if any(x is None for x in values):
        return None

    return digest_array(values)


def dependency_digest_object(
    inputs,
    node,
    key,
    parent_artifact=None,
):
    if node == "verify_data":
        result = {
            "generation": inputs["generation"],
            "checksum": inputs["checksum"],
            "cacheKey": key,
        }

    elif node == "prepare":
        result = {
            "canonicalData": inputs["canonicalData"],
            "prepareCode": inputs["prepareCode"],
            "prepareConfig": inputs["prepareConfig"],
            "cacheKey": key,
        }

    elif node == "train":
        result = {
            "prepareArtifact": parent_artifact,
            "trainCode": inputs["trainCode"],
            "trainConfig": inputs["trainConfig"],
            "runtime": inputs["runtime"],
            "cacheKey": key,
        }

    elif node == "evaluate":
        result = {
            "trainArtifact": parent_artifact,
            "canonicalData": inputs["canonicalData"],
            "evaluateCode": inputs["evaluateCode"],
            "evaluateConfig": inputs["evaluateConfig"],
            "cacheKey": key,
        }

    elif node == "register":
        result = {
            "evaluateArtifact": parent_artifact,
            "schemaDigest": inputs["schemaDigest"],
            "cacheKey": key,
        }

    else:
        result = {
            "registerArtifact": parent_artifact,
            "publishConfig": inputs["publishConfig"],
            "cacheKey": key,
        }

    return result


def parent_state(session, node):
    deps = node_dependencies(node)

    if not deps:
        return None

    return session["nodes"][deps[0]]


def parent_artifact(session, node):
    state = parent_state(session, node)

    if state is None:
        return None

    if state["status"] != "succeeded":
        return None

    return state["artifactDigest"]


def current_key(session, inputs, node):
    parent = parent_artifact(
        session,
        node,
    )

    return node_key(
        inputs,
        node,
        parent,
    )


def reset_revision(session, revision, inputs):
    session["revision"] = revision
    session["inputs"] = copy.deepcopy(inputs)
    session["inputFingerprint"] = canonical(
        inputs
    )

    session["nodes"] = {
        node: {
            "status": None,
            "attempt": None,
            "key": None,
            "artifactDigest": None,
            "eventId": None,
        }
        for node in NODES
    }


def cache_for_key(session, key):
    if key is None:
        return None

    return session["cache"].get(key)


def apply_cache_state(session, node, key):
    cached = cache_for_key(
        session,
        key,
    )

    if cached is None:
        return False

    session["nodes"][node] = {
        "status": "succeeded",
        "attempt": None,
        "key": key,
        "artifactDigest": cached[
            "artifactDigest"
        ],
        "eventId": cached["eventId"],
    }

    return True


def record_success(
    session,
    node,
    key,
    artifact,
    event_id,
):
    session["cache"][key] = {
        "artifactDigest": artifact,
        "eventId": event_id,
    }

    session["nodes"][node] = {
        "status": "succeeded",
        "attempt": None,
        "key": key,
        "artifactDigest": artifact,
        "eventId": event_id,
    }


def event_valid_semantically(event):
    """
    These are conditions that make an event ignorable rather
    than a request-level conflict.
    """
    return (
        event["status"] in STATUSES
        and event["node"] in NODES
        and valid_safe_positive(event["attempt"])
    )


def process_event(
    session,
    event,
    accepted,
    ignored,
):
    node = event["node"]
    event_id = event["eventId"]

    # Wrong revision is ignored and does not consume ID.
    if event["revision"] != session["revision"]:
        ignored.append(event_id)
        return None

    # Event must target the currently reusable key.
    key = current_key(
        session,
        session["inputs"],
        node,
    )

    if key is None:
        ignored.append(event_id)
        return None

    if event["key"] != key:
        ignored.append(event_id)
        return None

    # Parent unavailable.
    if node_dependencies(node):
        parent = parent_state(
            session,
            node,
        )

        if (
            parent is None
            or parent["status"] != "succeeded"
        ):
            ignored.append(event_id)
            return None

    state = session["nodes"][node]

    incoming_status = event["status"]
    incoming_attempt = event["attempt"]

    # --------------------------------------------------------
    # Existing immutable cache
    # --------------------------------------------------------

    cached = session["cache"].get(key)

    if cached is not None:
        if incoming_status == "succeeded":
            if (
                event["artifactDigest"]
                != cached["artifactDigest"]
            ):
                return "EVIDENCE_CONFLICT"

            # Exact evidence again is a replay-like no-op.
            ignored.append(event_id)
            return None

        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # No current state.
    # --------------------------------------------------------

    if state["status"] is None:

        if (
            incoming_status == "started"
            and incoming_attempt == 1
        ):
            session["nodes"][node] = {
                "status": "started",
                "attempt": 1,
                "key": key,
                "artifactDigest": None,
                "eventId": event_id,
            }

            accepted.append(event_id)
            return None

        # completion or attempt > 1 without start
        ignored.append(event_id)
        return None

    # --------------------------------------------------------
    # Started(n)
    # --------------------------------------------------------

    if state["status"] == "started":
        n = state["attempt"]

        if (
            incoming_attempt == n
            and incoming_status
            in {
                "succeeded",
                "retryable_failed",
                "terminal_failed",
            }
        ):
            if incoming_status == "succeeded":
                record_success(
                    session,
                    node,
                    key,
                    event["artifactDigest"],
                    event_id,
                )
            else:
                session["nodes"][node] = {
                    "status": incoming_status,
                    "attempt": n,
                    "key": key,
                    "artifactDigest": None,
                    "eventId": event_id,
                }

            accepted.append(event_id)
            return None

        # Lower attempts are ignored.
        if incoming_attempt < n:
            ignored.append(event_id)
            return None

        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # Retryable failure(n)
    # --------------------------------------------------------

    if state["status"] == "retryable_failed":
        n = state["attempt"]

        if (
            incoming_status == "started"
            and incoming_attempt == n + 1
        ):
            session["nodes"][node] = {
                "status": "started",
                "attempt": n + 1,
                "key": key,
                "artifactDigest": None,
                "eventId": event_id,
            }

            accepted.append(event_id)
            return None

        if incoming_attempt < n:
            ignored.append(event_id)
            return None

        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # Terminal failure
    # --------------------------------------------------------

    if state["status"] == "terminal_failed":
        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # Current success without cache should never happen,
    # but protect deterministically.
    # --------------------------------------------------------

    if state["status"] == "succeeded":
        if incoming_status == "succeeded":
            if (
                event["artifactDigest"]
                != state["artifactDigest"]
            ):
                return "EVIDENCE_CONFLICT"

        return "STATUS_CONFLICT"

    ignored.append(event_id)
    return None


def node_output(
    session,
    node,
    inputs,
):
    state = session["nodes"][node]

    key = current_key(
        session,
        inputs,
        node,
    )

    # If key is unavailable, dependency is pending/terminal.
    if key is None:

        deps = node_dependencies(node)

        if not deps:
            return {
                "node": node,
                "action": "block",
                "reasonCodes": [
                    "RUNNING"
                ],
                "dependencyDigests": {},
                "triggeringEventIds": [],
            }

        parent = session["nodes"][deps[0]]

        if parent["status"] == "terminal_failed":
            return {
                "node": node,
                "action": "block",
                "reasonCodes": [
                    "UPSTREAM_TERMINAL"
                ],
                "dependencyDigests": {},
                "triggeringEventIds": (
                    [parent["eventId"]]
                    if parent["eventId"]
                    else []
                ),
            }

        return {
            "node": node,
            "action": "block",
            "reasonCodes": [
                "UPSTREAM_PENDING"
            ],
            "dependencyDigests": {},
            "triggeringEventIds": (
                [parent["eventId"]]
                if parent["eventId"]
                else []
            ),
        }

    parent = parent_artifact(
        session,
        node,
    )

    deps = dependency_digest_object(
        inputs,
        node,
        key,
        parent,
    )

    cached = session["cache"].get(key)

    # Cache hit.
    if cached is not None:
        return {
            "node": node,
            "action": "reuse",
            "reasonCodes": [
                "CACHE_HIT"
            ],
            "dependencyDigests": deps,
            "triggeringEventIds": [
                cached["eventId"]
            ],
        }

    # Current node state.
    if state["key"] == key:

        if state["status"] == "started":
            return {
                "node": node,
                "action": "block",
                "reasonCodes": [
                    "RUNNING"
                ],
                "dependencyDigests": deps,
                "triggeringEventIds": [
                    state["eventId"]
                ],
            }

        if state["status"] == "retryable_failed":
            return {
                "node": node,
                "action": "rerun",
                "reasonCodes": [
                    "RETRYABLE_FAILURE"
                ],
                "dependencyDigests": deps,
                "triggeringEventIds": [
                    state["eventId"]
                ],
            }

        if state["status"] == "terminal_failed":
            return {
                "node": node,
                "action": "block",
                "reasonCodes": [
                    "TERMINAL_FAILURE"
                ],
                "dependencyDigests": deps,
                "triggeringEventIds": [
                    state["eventId"]
                ],
            }

    return {
        "node": node,
        "action": "rerun",
        "reasonCodes": [
            "CACHE_MISS"
        ],
        "dependencyDigests": deps,
        "triggeringEventIds": [],
    }


@app.post("/pipeline")
async def pipeline(request: Request):

    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            {"error": "INVALID_REQUEST"},
            status_code=409,
        )

    if not validate_request_shape(body):
        return JSONResponse(
            {"error": "INVALID_REQUEST"},
            status_code=409,
        )

    session_name = body["session"]
    revision = body["revision"]
    inputs = body["inputs"]
    events = body["events"]

    session = get_session(session_name)

    # --------------------------------------------------------
    # Revision handling
    # --------------------------------------------------------

    if session["revision"] is None:
        reset_revision(
            session,
            revision,
            inputs,
        )

    elif revision < session["revision"]:
        # Older revision request: its well-formed events are
        # ignored, while the current state is read back.
        pass

    elif revision > session["revision"]:
        reset_revision(
            session,
            revision,
            inputs,
        )

    else:
        # Same revision: every input, including extra metadata,
        # must match.
        if (
            canonical(inputs)
            != session["inputFingerprint"]
        ):
            return JSONResponse(
                {"error": "REVISION_CONFLICT"},
                status_code=409,
            )

    # --------------------------------------------------------
    # Validate event structure before mutating anything.
    # --------------------------------------------------------

    for event in events:
        if not validate_event_shape(event):
            return JSONResponse(
                {"error": "INVALID_EVENT"},
                status_code=409,
            )

    # Work on a deep copy so any 409 rolls back the entire
    # batch.
    working = copy.deepcopy(session)

    accepted = []
    ignored = []

    # --------------------------------------------------------
    # Event ID handling + transitions.
    # --------------------------------------------------------

    for event in events:
        event_id = event["eventId"]

        # Older revision events are ignored before ID handling.
        if event["revision"] != working["revision"]:
            ignored.append(event_id)
            continue

        canonical_event = canonical(event)

        if event_id in working["events"]:

            if (
                working["events"][event_id]
                == canonical_event
            ):
                ignored.append(event_id)
                continue

            # Different payload using same global event ID.
            return JSONResponse(
                {"error": "EVENT_ID_CONFLICT"},
                status_code=409,
            )

        # Semantic invalidity is ignored and does not consume ID.
        #
        # Structural invalidity was already rejected above.
        if (
            event["status"] not in STATUSES
            or event["node"] not in NODES
            or not valid_safe_positive(
                event["attempt"]
            )
        ):
            ignored.append(event_id)
            continue

        result = process_event(
            working,
            event,
            accepted,
            ignored,
        )

        if result is not None:
            return JSONResponse(
                {"error": result},
                status_code=409,
            )

        # Only accepted or otherwise valid exact events consume
        # their IDs. Wrong key/revision/unavailable parent events
        # do not consume IDs.
        if event_id in accepted:
            working["events"][
                event_id
            ] = canonical_event

    # --------------------------------------------------------
    # Commit atomically.
    # --------------------------------------------------------

    SESSIONS[session_name] = working

    # --------------------------------------------------------
    # Response
    # --------------------------------------------------------

    nodes = [
        node_output(
            working,
            node,
            working["inputs"],
        )
        for node in NODES
    ]

    return JSONResponse({
        "revision": working["revision"],
        "acceptedEventIds": accepted,
        "ignoredEventIds": ignored,
        "nodes": nodes,
    })
