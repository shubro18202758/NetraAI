"""Agent chat endpoint — natural language interface to the agentic subsystem.

Provides ``POST /api/agent/chat`` for sending queries that the agent
processes through the ReAct loop, ``GET /api/agent/status`` for
health checks, ``POST /api/agent/chat/stream`` for SSE streaming,
and ``POST /api/agent/compose`` for NL workflow design.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/agent", tags=["agent"])


# ── Request / Response models ─────────────────────────────────────


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = Field(
        default=None,
        max_length=64,
        description="Session ID for multi-turn conversations",
    )


class StepDetail(BaseModel):
    step: int
    thought: str = ""
    tool: str | None = None
    observation: str | None = None
    answer: str | None = None
    elapsed_ms: float = 0.0


class ChatResponse(BaseModel):
    answer: str
    steps: list[StepDetail] = Field(default_factory=list)
    total_steps: int = 0
    elapsed_ms: float = 0.0
    success: bool = True
    error: str | None = None
    session_id: str | None = None
    intent: str | None = None
    agent_role: str | None = None


class AgentStatus(BaseModel):
    running: bool
    tool_count: int
    available_tools: list[str]


class FeedbackRequest(BaseModel):
    detection_id: str = Field(..., min_length=1, max_length=200)
    feedback_type: str = Field(..., pattern="^(confirm|correct|reject)$")
    original_text: str = Field(..., min_length=1, max_length=200)
    corrected_text: str = Field(default="", max_length=200)
    camera_id: str = Field(default="unknown", max_length=100)
    notes: str = Field(default="", max_length=500)


class FeedbackResponse(BaseModel):
    status: str
    feedback_type: str
    detection_id: str


# ── Endpoints ─────────────────────────────────────────────────────


@router.post("/chat", response_model=ChatResponse)
async def agent_chat(body: ChatRequest, request: Request) -> ChatResponse:
    """Send a natural-language message to the agent.

    The agent uses a multi-step ReAct reasoning loop to answer queries
    about the detection pipeline, detection history, system health, and more.
    """
    coordinator = getattr(request.app.state, "agent_coordinator", None)
    if coordinator is None or not coordinator.is_running:
        raise HTTPException(
            status_code=503,
            detail=(
                "Agent coordinator is not running in standalone mode. "
                "Use POST /api/agent/compose/stream for workflow design, "
                "or /api/analysis/* endpoints for risk, impact, flag-reasoning, "
                "and technical-metrics analysis."
            ),
        )

    # Classify intent for response metadata
    from uni_vision.agent.intent import classify_intent
    from uni_vision.agent.sub_agents import route_to_role

    classification = classify_intent(body.message)
    role = route_to_role(classification.primary_intent)

    response = await coordinator.chat(body.message, session_id=body.session_id)

    step_details = []
    for s in response.steps:
        tool_name = None
        if s.action:
            tool_name = s.action.get("tool")
        step_details.append(
            StepDetail(
                step=s.step_number,
                thought=s.thought,
                tool=tool_name,
                observation=s.observation[:500] if s.observation else None,
                answer=s.answer,
                elapsed_ms=s.elapsed_ms,
            )
        )

    return ChatResponse(
        answer=response.answer,
        steps=step_details,
        total_steps=response.total_steps,
        elapsed_ms=response.total_elapsed_ms,
        success=response.success,
        error=response.error,
        session_id=body.session_id,
        intent=classification.primary_intent.value,
        agent_role=role.value,
    )


@router.post("/chat/stream")
async def agent_chat_stream(body: ChatRequest, request: Request) -> StreamingResponse:
    """SSE streaming version of agent chat.

    Sends incremental events as the agent reasons:
    ``thought``, ``tool_call``, ``observation``, ``answer``, ``done``.
    """
    coordinator = getattr(request.app.state, "agent_coordinator", None)
    if coordinator is None or not coordinator.is_running:
        raise HTTPException(
            status_code=503,
            detail=(
                "Agent coordinator is not running in standalone mode. "
                "Use POST /api/agent/compose/stream for workflow design, "
                "or /api/analysis/* endpoints for risk, impact, flag-reasoning, "
                "and technical-metrics analysis."
            ),
        )

    from uni_vision.agent.intent import classify_intent
    from uni_vision.agent.sub_agents import route_to_role

    classification = classify_intent(body.message)
    role = route_to_role(classification.primary_intent)

    async def event_stream():
        t0 = time.perf_counter()
        try:
            response = await coordinator.chat(body.message, session_id=body.session_id)

            # Emit each reasoning step
            for s in response.steps:
                if s.thought:
                    yield _sse_event("thought", {
                        "step": s.step_number,
                        "content": s.thought,
                    })
                if s.action:
                    yield _sse_event("tool_call", {
                        "step": s.step_number,
                        "tool": s.action.get("tool", ""),
                    })
                if s.observation:
                    yield _sse_event("observation", {
                        "step": s.step_number,
                        "content": s.observation[:500],
                    })
                if s.answer:
                    yield _sse_event("answer", {
                        "step": s.step_number,
                        "content": s.answer,
                    })

            # Final done event
            elapsed = (time.perf_counter() - t0) * 1000
            yield _sse_event("done", {
                "answer": response.answer,
                "total_steps": response.total_steps,
                "elapsed_ms": round(elapsed, 1),
                "success": response.success,
                "intent": classification.primary_intent.value,
                "role": role.value,
                "session_id": body.session_id,
            })

        except Exception as exc:
            logger.error("agent_stream_error: %s", exc)
            yield _sse_event("error", {"message": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _sse_event(event_type: str, data: dict[str, Any]) -> str:
    """Format a Server-Sent Event string."""
    payload = json.dumps(data, default=str)
    return f"event: {event_type}\ndata: {payload}\n\n"


@router.get("/status", response_model=AgentStatus)
async def agent_status(request: Request) -> AgentStatus:
    """Check agent health and list available tools."""
    coordinator = getattr(request.app.state, "agent_coordinator", None)
    if coordinator is None:
        return AgentStatus(running=False, tool_count=0, available_tools=[])

    return AgentStatus(
        running=coordinator.is_running,
        tool_count=coordinator.tool_count,
        available_tools=coordinator._registry.tool_names,
    )


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(body: FeedbackRequest, request: Request) -> FeedbackResponse:
    """Record operator feedback on a detection result.

    Use to confirm correct readings, provide corrections for misreads,
    or reject invalid detections.  Feedback is stored in the knowledge
    base and used to improve detection accuracy.
    """
    coordinator = getattr(request.app.state, "agent_coordinator", None)
    if coordinator is None or not coordinator.is_running:
        raise HTTPException(status_code=503, detail="Agent not available")

    from uni_vision.agent.knowledge import FeedbackEntry

    kb = coordinator._knowledge

    if body.feedback_type == "correct" and not body.corrected_text:
        raise HTTPException(
            status_code=422,
            detail="corrected_text required when feedback_type is 'correct'",
        )

    entry = FeedbackEntry(
        detection_id=body.detection_id,
        original_text=body.original_text,
        corrected_text=body.corrected_text or body.original_text,
        feedback_type=body.feedback_type,
        camera_id=body.camera_id,
        notes=body.notes,
    )
    kb.record_feedback(entry)

    logger.info(
        "feedback_recorded type=%s detection=%s",
        body.feedback_type,
        body.detection_id,
    )

    return FeedbackResponse(
        status="recorded",
        feedback_type=body.feedback_type,
        detection_id=body.detection_id,
    )


@router.get("/sessions")
async def list_sessions(request: Request) -> dict[str, Any]:
    """List active conversation sessions."""
    coordinator = getattr(request.app.state, "agent_coordinator", None)
    if coordinator is None:
        return {"sessions": [], "total": 0}

    sessions = coordinator._sessions.list_sessions()
    return {"sessions": sessions, "total": len(sessions)}


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str, request: Request) -> dict[str, str]:
    """Delete a conversation session."""
    coordinator = getattr(request.app.state, "agent_coordinator", None)
    if coordinator is None:
        raise HTTPException(status_code=503, detail="Agent not available")

    if coordinator._sessions.delete_session(session_id):
        return {"status": "deleted", "session_id": session_id}
    raise HTTPException(status_code=404, detail="Session not found")


@router.get("/monitor")
async def monitor_status(request: Request) -> dict[str, Any]:
    """Get autonomous monitor status and recent alerts."""
    coordinator = getattr(request.app.state, "agent_coordinator", None)
    if coordinator is None or coordinator._monitor is None:
        return {"running": False, "alerts": []}

    stats = coordinator._monitor.get_stats()
    stats["recent_alerts"] = coordinator._monitor.recent_alerts
    return stats


@router.get("/agents")
async def list_agents(request: Request) -> dict[str, Any]:
    """List available sub-agent roles and their tool allocations."""
    from uni_vision.agent.sub_agents import PROFILES

    agents = []
    for role, profile in PROFILES.items():
        agents.append(
            {
                "role": role.value,
                "display_name": profile.display_name,
                "tool_count": len(profile.tool_whitelist),
                "tools": sorted(profile.tool_whitelist),
            }
        )
    return {"agents": agents, "total": len(agents)}


@router.get("/audit")
async def audit_trail(request: Request) -> dict[str, Any]:
    """Get recent agent audit entries (buffered, not yet flushed)."""
    coordinator = getattr(request.app.state, "agent_coordinator", None)
    if coordinator is None:
        return {"entries": [], "pending": 0}

    return {
        "entries": coordinator._audit.get_recent(limit=30),
        "pending": coordinator._audit.pending_count,
    }


# ── Workflow composition endpoint ─────────────────────────────────


class ComposeRequest(BaseModel):
    description: str = Field(..., min_length=1, max_length=4000)


class ComposeBlockModel(BaseModel):
    type: str
    id: str
    config: dict[str, Any] = Field(default_factory=dict)


class ComposeConnectionModel(BaseModel):
    from_block: str
    from_port: str
    to_block: str
    to_port: str


class ComposeResponse(BaseModel):
    name: str = ""
    description: str = ""
    blocks: list[ComposeBlockModel] = Field(default_factory=list)
    connections: list[ComposeConnectionModel] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    success: bool = False


@router.post("/compose", response_model=ComposeResponse)
async def compose_workflow(body: ComposeRequest, request: Request) -> ComposeResponse:
    """Generate a pipeline graph from a natural-language description.

    Uses the Qwen 3.5 DomainExpert role with consensus + adjudication
    to translate the user's workflow description into a concrete pipeline
    graph with blocks and connections.
    """
    from uni_vision.agent.llm_client import build_ollama_client
    from uni_vision.agent.workflow_composer import WorkflowComposer

    # Get config and build client
    config = getattr(request.app.state, "config", None)
    registry = getattr(request.app.state, "block_registry", None)
    swarm = getattr(request.app.state, "swarm", None)
    if registry is None:
        raise HTTPException(status_code=503, detail="Block registry not initialised")

    client = build_ollama_client(
        config, role="DomainExpert", consensus=True, swarm=swarm
    )

    composer = WorkflowComposer(client, registry)
    result = await composer.compose(body.description)

    return ComposeResponse(
        name=result.name,
        description=result.description,
        blocks=[
            ComposeBlockModel(type=b.type, id=b.id, config=b.config)
            for b in result.blocks
        ],
        connections=[
            ComposeConnectionModel(
                from_block=c.from_block,
                from_port=c.from_port,
                to_block=c.to_block,
                to_port=c.to_port,
            )
            for c in result.connections
        ],
        validation_errors=result.validation_errors,
        success=result.success,
    )


# ── Streaming agentic compose ────────────────────────────────────


class ComposeStreamRequest(BaseModel):
    description: str = Field(..., min_length=1, max_length=4000)


class RefineStreamRequest(BaseModel):
    instruction: str = Field(..., min_length=1, max_length=4000)
    existing_workflow: dict[str, Any] = Field(...)


@router.post("/compose/stream")
async def compose_workflow_stream(
    body: ComposeStreamRequest, request: Request
) -> StreamingResponse:
    """SSE streaming agentic workflow composition.

    Yields incremental events as the agent reasons through the design:
    ``analyzing``, ``selecting``, ``designing``, ``validating``,
    ``complete``, ``error``.
    """
    from uni_vision.agent.llm_client import build_ollama_client
    from uni_vision.agent.workflow_composer import WorkflowComposer

    config = getattr(request.app.state, "config", None)
    registry = getattr(request.app.state, "block_registry", None)
    swarm = getattr(request.app.state, "swarm", None)
    if registry is None:
        raise HTTPException(status_code=503, detail="Block registry not initialised")

    client = build_ollama_client(
        config, role="DomainExpert", consensus=True, swarm=swarm
    )
    composer = WorkflowComposer(client, registry)

    async def event_stream():
        try:
            async for event in composer.compose_stream(body.description):
                yield _sse_event(event.get("phase", "info"), event)
        except Exception as exc:
            logger.error("compose_stream_error: %s", exc)
            yield _sse_event("error", {"message": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/compose/refine")
async def refine_workflow_stream(
    body: RefineStreamRequest, request: Request
) -> StreamingResponse:
    """SSE streaming workflow refinement.

    Takes an existing workflow and a refinement instruction, streams
    the agent's reasoning as it modifies the pipeline.
    """
    from uni_vision.agent.llm_client import build_ollama_client
    from uni_vision.agent.workflow_composer import WorkflowComposer

    config = getattr(request.app.state, "config", None)
    registry = getattr(request.app.state, "block_registry", None)
    swarm = getattr(request.app.state, "swarm", None)
    if registry is None:
        raise HTTPException(status_code=503, detail="Block registry not initialised")

    client = build_ollama_client(
        config, role="DomainExpert", consensus=True, swarm=swarm
    )
    composer = WorkflowComposer(client, registry)

    async def event_stream():
        try:
            async for event in composer.refine_stream(
                body.instruction, body.existing_workflow
            ):
                yield _sse_event(event.get("phase", "info"), event)
        except Exception as exc:
            logger.error("compose_refine_error: %s", exc)
            yield _sse_event("error", {"message": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
