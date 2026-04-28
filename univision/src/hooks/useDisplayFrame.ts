/**
 * useDisplayFrame — throttles frame updates so each frame is visible
 * for a minimum hold duration.  The raw detection loop can produce
 * frames faster than the human eye can register (20+ fps), causing
 * the preview to blink.  This hook smooths playback by pinning the
 * currently-displayed frame for at least `minHoldMs` before swapping
 * to the newest one.  Anomaly frames are held longer so operators
 * always notice them.
 */
import { useEffect, useRef, useState } from "react";

export interface DisplayFrameOptions {
  /** Minimum ms each non-anomaly frame stays on screen. */
  minHoldMs?: number;
  /** Minimum ms each anomaly frame stays on screen. */
  anomalyHoldMs?: number;
}

export function useDisplayFrame<
  T extends { anomaly?: boolean } | null | undefined,
>(
  incoming: T,
  { minHoldMs = 350, anomalyHoldMs = 650 }: DisplayFrameOptions = {},
): T {
  const [displayed, setDisplayed] = useState<T>(incoming);
  const lastSwapRef = useRef<number>(0);
  const pendingTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const pendingFrameRef = useRef<T>(incoming);

  useEffect(() => {
    pendingFrameRef.current = incoming;

    const now = Date.now();
    const hold = displayed?.anomaly ? anomalyHoldMs : minHoldMs;
    const elapsed = now - lastSwapRef.current;

    // First frame — show immediately.
    if (!displayed) {
      setDisplayed(incoming);
      lastSwapRef.current = now;
      return;
    }

    if (elapsed >= hold) {
      // Enough time has passed — swap right away.
      setDisplayed(incoming);
      lastSwapRef.current = now;
    } else {
      // Schedule a swap for when the hold window expires.  Overwrite
      // any previously-scheduled swap so we always land on the newest
      // pending frame.
      if (pendingTimerRef.current) {
        clearTimeout(pendingTimerRef.current);
      }
      pendingTimerRef.current = setTimeout(() => {
        setDisplayed(pendingFrameRef.current);
        lastSwapRef.current = Date.now();
        pendingTimerRef.current = null;
      }, hold - elapsed);
    }

    return () => {
      // Cleanup on unmount is handled in the separate effect below;
      // leave pending timer running here to survive renders.
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [incoming, minHoldMs, anomalyHoldMs]);

  // Cleanup on unmount.
  useEffect(() => {
    return () => {
      if (pendingTimerRef.current) {
        clearTimeout(pendingTimerRef.current);
        pendingTimerRef.current = null;
      }
    };
  }, []);

  return displayed;
}
