import { useEffect } from "react";
import { LeftSidebar } from "../components/layout/LeftSidebar";
import { RightPanel } from "../components/layout/RightPanel";
import { Topbar } from "../components/layout/Topbar";
import { StatusBar } from "../components/layout/StatusBar";
import { WorkbenchCanvas } from "../components/canvas/WorkbenchCanvas";
import { PipelineVisionTheater } from "../components/pipeline/PipelineVisionTheater";
import { AutonomousPipelineView } from "../components/pipeline/AutonomousPipelineView";
import { ToastContainer } from "../components/feedback/ToastContainer";
import { usePipelineMonitorStore } from "../store/pipelineMonitorStore";
import { useUiStore } from "../store/uiStore";

export function AppShell() {
  // Keep pipeline WebSocket connected at all times so events are never
  // missed regardless of which right-panel tab is active.
  const startMonitoring = usePipelineMonitorStore((s) => s.startMonitoring);
  const pipelineTheater = useUiStore((s) => s.pipelineTheater);
  const autonomousMode = useUiStore((s) => s.autonomousMode);
  useEffect(() => {
    const cleanup = startMonitoring();
    return cleanup;
  }, [startMonitoring]);
  return (
    <div className="flex h-screen flex-col bg-white text-stone-800">
      <Topbar />
      <main className="grid flex-1 grid-cols-[300px_1fr_360px] gap-px px-0 pb-0 pt-0 overflow-hidden min-h-0 bg-stone-200">
        <LeftSidebar />
        <section className="overflow-hidden bg-amber-100 relative h-full">
          {autonomousMode ? (
            <AutonomousPipelineView />
          ) : pipelineTheater ? (
            <PipelineVisionTheater />
          ) : (
            <WorkbenchCanvas />
          )}
        </section>
        <RightPanel />
      </main>
      <StatusBar />
      <ToastContainer />
    </div>
  );
}
