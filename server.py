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

INPUTS = [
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

# session -> persistent state
SESSIONS = {}


def utf8(value):
    return value.encode("utf-8")


def compact(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def fingerprint(value):
    # Used only for comparing JSON structures.
    return compact(value)


def digest(values):
    raw = compact(values).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def valid_string(value):
    return isinstance(value, str) and len(value) > 0


def positive_safe_int(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 < value <= SAFE_INT
    )


def make_session():
    return {
        "revision": None,
        "inputs": None,
        "inputFingerprint": None,

        # Current revision's runtime state.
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

        # Immutable successful content-addressed cache.
        #
        # key -> {
        #     "artifactDigest": ...,
        #     "eventId": ...
        # }
        "cache": {},

        # Only accepted events are recorded here.
        #
        # eventId -> compact canonical JSON
        "eventIds": {},
    }


def error(code):
    return JSONResponse(
        {"error": code},
        status_code=409,
    )


def validate_request(body):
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

    if not positive_safe_int(body["revision"]):
        return False

    if not isinstance(body["inputs"], dict):
        return False

    # Required inputs must all be present and non-empty.
    # Extra metadata is intentionally allowed.
    for name in INPUTS:
        if not valid_string(
            body["inputs"].get(name)
        ):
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

    if not positive_safe_int(event["revision"]):
        return False

    # Node is checked separately because an unknown/wrong node
    # is an ignorable event according to the specification.
    if not isinstance(event["node"], str):
        return False

    if event["status"] not in STATUSES:
        return False

    if not positive_safe_int(event["attempt"]):
        return False

    if not isinstance(event["key"], str):
        return False

    status = event["status"]

    if status == "succeeded":
        if not valid_string(
            event["artifactDigest"]
        ):
            return False
    else:
        if event["artifactDigest"] is not None:
            return False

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

        if event["receiptId"] != expected:
            return False
    else:
        if event["receiptId"] is not None:
            return False

    return True


def parent(node):
    index = NODES.index(node)

    if index == 0:
        return None

    return NODES[index - 1]


def dependency_artifact(
    session,
    node,
):
    p = parent(node)

    if p is None:
        return None

    state = session["nodes"][p]

    if state["status"] != "succeeded":
        return None

    return state["artifactDigest"]


def make_key(
    inputs,
    node,
    parent_artifact,
):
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

    if any(value is None for value in values):
        return None

    return digest(values)


def dependency_digests(
    inputs,
    node,
    cache_key,
    parent_artifact,
):
    if node == "verify_data":
        return {
            "generation": inputs["generation"],
            "checksum": inputs["checksum"],
            "cacheKey": cache_key,
        }

    if node == "prepare":
        return {
            "canonicalData": inputs["canonicalData"],
            "prepareCode": inputs["prepareCode"],
            "prepareConfig": inputs["prepareConfig"],
            "cacheKey": cache_key,
        }

    if node == "train":
        return {
            "prepareArtifact": parent_artifact,
            "trainCode": inputs["trainCode"],
            "trainConfig": inputs["trainConfig"],
            "runtime": inputs["runtime"],
            "cacheKey": cache_key,
        }

    if node == "evaluate":
        return {
            "trainArtifact": parent_artifact,
            "canonicalData": inputs["canonicalData"],
            "evaluateCode": inputs["evaluateCode"],
            "evaluateConfig": inputs["evaluateConfig"],
            "cacheKey": cache_key,
        }

    if node == "register":
        return {
            "evaluateArtifact": parent_artifact,
            "schemaDigest": inputs["schemaDigest"],
            "cacheKey": cache_key,
        }

    return {
        "registerArtifact": parent_artifact,
        "publishConfig": inputs["publishConfig"],
        "cacheKey": cache_key,
    }


def reset_revision(
    session,
    revision,
    inputs,
):
    session["revision"] = revision
    session["inputs"] = copy.deepcopy(inputs)

    # IMPORTANT:
    # The entire input object is fingerprinted, including
    # extra metadata.
    session["inputFingerprint"] = fingerprint(
        inputs
    )

    # Attempts / terminal state belong to the revision.
    # Successful cache remains untouched.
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


def hydrate_cache(session):
    """
    Walk the fixed DAG in order.

    A downstream cache key is computed only after its parent
    has become reusable. This is the important parent-gate.
    """
    inputs = session["inputs"]

    for node in NODES:
        state = session["nodes"][node]

        # A node with an active current-revision state is not
        # overwritten here.
        if state["status"] in {
            "started",
            "retryable_failed",
            "terminal_failed",
        }:
            continue

        parent_artifact = dependency_artifact(
            session,
            node,
        )

        key = make_key(
            inputs,
            node,
            parent_artifact,
        )

        if key is None:
            continue

        cached = session["cache"].get(key)

        if cached is None:
            continue

        # Immutable cache reuse.
        session["nodes"][node] = {
            "status": "succeeded",
            "attempt": None,
            "key": key,
            "artifactDigest": cached[
                "artifactDigest"
            ],
            "eventId": cached["eventId"],
        }


def current_key_and_parent(
    session,
    node,
):
    p = parent(node)

    if p is None:
        parent_artifact = None
    else:
        pstate = session["nodes"][p]

        if pstate["status"] != "succeeded":
            return None, None

        parent_artifact = pstate[
            "artifactDigest"
        ]

    key = make_key(
        session["inputs"],
        node,
        parent_artifact,
    )

    return key, parent_artifact


def cache_success(
    session,
    node,
    key,
    artifact,
    event_id,
):
    # First successful artifact permanently owns the key.
    existing = session["cache"].get(key)

    if existing is not None:
        return existing["artifactDigest"] == artifact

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

    return True


def process_event(
    session,
    event,
    accepted,
    ignored,
):
    node = event["node"]
    event_id = event["eventId"]

    # Wrong revision is explicitly ignored.
    if event["revision"] != session["revision"]:
        ignored.append(event_id)
        return None

    # Unknown node is a wrong node and is ignored.
    if node not in NODES:
        ignored.append(event_id)
        return None

    # Invalid attempt/status/artifact/receipt are ignored.
    # Structural shape has already been checked.
    if not positive_safe_int(
        event["attempt"]
    ):
        ignored.append(event_id)
        return None

    if event["status"] not in STATUSES:
        ignored.append(event_id)
        return None

    # Parent must already be reusable.
    key, parent_artifact = (
        current_key_and_parent(
            session,
            node,
        )
    )

    if key is None:
        ignored.append(event_id)
        return None

    # Wrong key is ignored.
    if event["key"] != key:
        ignored.append(event_id)
        return None

    state = session["nodes"][node]

    # --------------------------------------------------------
    # Immutable successful cache.
    # --------------------------------------------------------

    cached = session["cache"].get(key)

    if cached is not None:
        if event["status"] == "succeeded":
            if (
                event["artifactDigest"]
                != cached["artifactDigest"]
            ):
                return "EVIDENCE_CONFLICT"

            # Same evidence but a different new event:
            # state is already immutable.
            ignored.append(event_id)
            return None

        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # No current state.
    # --------------------------------------------------------

    if state["status"] is None:
        # Only started(1) can begin a node.
        if (
            event["status"] == "started"
            and event["attempt"] == 1
        ):
            session["nodes"][node] = {
                "status": "started",
                "attempt": 1,
                "key": key,
                "artifactDigest": None,
                "eventId": event_id,
            }

            accepted.append(event_id)
            session["eventIds"][event_id] = (
                compact(event)
            )
            return None

        # Completion or attempt > 1 without start.
        ignored.append(event_id)
        return None

    # --------------------------------------------------------
    # started(n)
    # --------------------------------------------------------

    if state["status"] == "started":
        n = state["attempt"]

        if event["attempt"] < n:
            ignored.append(event_id)
            return None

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
                ok = cache_success(
                    session,
                    node,
                    key,
                    event["artifactDigest"],
                    event_id,
                )

                if not ok:
                    return "EVIDENCE_CONFLICT"

            else:
                session["nodes"][node] = {
                    "status": event["status"],
                    "attempt": n,
                    "key": key,
                    "artifactDigest": None,
                    "eventId": event_id,
                }

            accepted.append(event_id)
            session["eventIds"][event_id] = (
                compact(event)
            )
            return None

        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # retryable_failed(n)
    # --------------------------------------------------------

    if state["status"] == "retryable_failed":
        n = state["attempt"]

        if event["attempt"] < n:
            ignored.append(event_id)
            return None

        if (
            event["status"] == "started"
            and event["attempt"] == n + 1
        ):
            session["nodes"][node] = {
                "status": "started",
                "attempt": n + 1,
                "key": key,
                "artifactDigest": None,
                "eventId": event_id,
            }

            accepted.append(event_id)
            session["eventIds"][event_id] = (
                compact(event)
            )
            return None

        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # terminal_failed
    # --------------------------------------------------------

    if state["status"] == "terminal_failed":
        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # succeeded without a cache should not normally occur.
    # --------------------------------------------------------

    if state["status"] == "succeeded":
        if event["status"] == "succeeded":
            if (
                event["artifactDigest"]
                != state["artifactDigest"]
            ):
                return "EVIDENCE_CONFLICT"

        return "STATUS_CONFLICT"

    ignored.append(event_id)
    return None


def node_response(
    session,
    node,
):
    inputs = session["inputs"]

    # Parent state is evaluated first.
    p = parent(node)

    if p is not None:
        parent_state = session["nodes"][p]

        if (
            parent_state["status"]
            == "terminal_failed"
        ):
            return {
                "node": node,
                "action": "block",
                "reasonCodes": [
                    "UPSTREAM_TERMINAL"
                ],
                "dependencyDigests": (
                    dependency_digests(
                        inputs,
                        node,
                        None,
                        None,
                    )
                ),
                "triggeringEventIds": (
                    [parent_state["eventId"]]
                    if parent_state["eventId"]
                    else []
                ),
            }

        if (
            parent_state["status"]
            != "succeeded"
        ):
            return {
                "node": node,
                "action": "block",
                "reasonCodes": [
                    "UPSTREAM_PENDING"
                ],
                "dependencyDigests": (
                    dependency_digests(
                        inputs,
                        node,
                        None,
                        None,
                    )
                ),
                "triggeringEventIds": (
                    [parent_state["eventId"]]
                    if parent_state["eventId"]
                    else []
                ),
            }

    # Parent is reusable, so now the key exists.
    parent_artifact = (
        None
        if p is None
        else session["nodes"][p][
            "artifactDigest"
        ]
    )

    key = make_key(
        inputs,
        node,
        parent_artifact,
    )

    deps = dependency_digests(
        inputs,
        node,
        key,
        parent_artifact,
    )

    state = session["nodes"][node]

    # Successful cache/current success.
    if state["status"] == "succeeded":
        return {
            "node": node,
            "action": "reuse",
            "reasonCodes": [
                "CACHE_HIT"
            ],
            "dependencyDigests": deps,
            "triggeringEventIds": [
                state["eventId"]
            ],
        }

    # Running.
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

    # Retryable.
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

    # Terminal.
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

    # No cache/current attempt.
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
        return error("INVALID_REQUEST")

    if not validate_request(body):
        return error("INVALID_REQUEST")

    session_name = body["session"]
    revision = body["revision"]
    inputs = body["inputs"]
    events = body["events"]

    # --------------------------------------------------------
    # Obtain or create session.
    # --------------------------------------------------------

    if session_name in SESSIONS:
        original = SESSIONS[session_name]
    else:
        original = make_session()

    # Work on a copy. Nothing is committed until the entire
    # batch succeeds.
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
        # events are ignored, current state is returned.
        pass

    elif revision > working["revision"]:
        # New revision replaces inputs and current attempt/
        # terminal state. Successful cache survives.
        reset_revision(
            working,
            revision,
            inputs,
        )

    else:
        # Same revision must have exactly the same complete
        # inputs, including extra metadata.
        if (
            fingerprint(inputs)
            != working["inputFingerprint"]
        ):
            return error("REVISION_CONFLICT")

    # --------------------------------------------------------
    # Hydrate successful cache entries in DAG order.
    #
    # This is deliberately before event processing so a
    # downstream event can use a parent that became reusable
    # through an immutable cache hit.
    # --------------------------------------------------------

    hydrate_cache(working)

    accepted = []
    ignored = []

    # --------------------------------------------------------
    # First validate event object shapes.
    #
    # This prevents a malformed later event from partially
    # committing earlier events.
    # --------------------------------------------------------

    for event in events:
        if not validate_event_shape(event):
            return error("INVALID_EVENT")

    # --------------------------------------------------------
    # Process events in exact input order.
    # --------------------------------------------------------

    for event in events:
        event_id = event["eventId"]

        # Wrong revision events are ignored and do not reserve
        # their IDs.
        if event["revision"] != working["revision"]:
            ignored.append(event_id)
            continue

        # Exact replay of an accepted event.
        if event_id in working["eventIds"]:
            old = working["eventIds"][event_id]

            if old == compact(event):
                ignored.append(event_id)
                continue

            return error("EVENT_ID_CONFLICT")

        # Invalid status/attempt/artifact/receipt are ignored.
        # The shape validator catches structural failures.
        if event["status"] not in STATUSES:
            ignored.append(event_id)
            continue

        if not positive_safe_int(
            event["attempt"]
        ):
            ignored.append(event_id)
            continue

        # Unknown node is simply a wrong node.
        if event["node"] not in NODES:
            ignored.append(event_id)
            continue

        # Invalid receipt/artifact is ignored.
        if event["status"] == "succeeded":
            if not valid_string(
                event["artifactDigest"]
            ):
                ignored.append(event_id)
                continue
        else:
            if event["artifactDigest"] is not None:
                ignored.append(event_id)
                continue

        node = event["node"]

        if (
            node in {"register", "publish"}
            and event["status"] == "succeeded"
        ):
            expected_receipt = (
                "receipt:"
                + node
                + ":"
                + event["key"]
            )

            if event["receiptId"] != expected_receipt:
                ignored.append(event_id)
                continue

        elif event["receiptId"] is not None:
            ignored.append(event_id)
            continue

        result = process_event(
            working,
            event,
            accepted,
            ignored,
        )

        if result is not None:
            # No mutation escapes because we are working on a
            # deep copy.
            return error(result)

    # --------------------------------------------------------
    # Commit only after the whole batch succeeds.
    # --------------------------------------------------------

    SESSIONS[session_name] = working

    # --------------------------------------------------------
    # Readback in fixed DAG order.
    # --------------------------------------------------------

    nodes = [
        node_response(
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
