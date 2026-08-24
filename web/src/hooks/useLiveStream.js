import { useCallback, useEffect, useRef, useState } from 'react'
import { liveUrl } from '../api'

/**
 * Drives /ws/live.
 *
 * The socket is a genuine re-run of the engines server-side, so events arrive
 * with the router's own verdicts attached. This hook only accumulates them.
 *
 * Seeking is asynchronous by nature: the server fast-forwards through history
 * to warm the site baselines before it emits anything, and reports progress
 * while it does. `phase` exposes that so the UI can say what is happening
 * rather than appearing frozen.
 */
export function useLiveStream({ onAlert, onSite, onDetection }) {
  const wsRef = useRef(null)
  const [phase, setPhase] = useState('idle')   // idle | seeking | streaming | ended | error
  const [seekProgress, setSeekProgress] = useState(null)
  const [simTime, setSimTime] = useState(null)
  const [liveStats, setLiveStats] = useState(null)
  const [error, setError] = useState(null)

  const cbs = useRef({ onAlert, onSite, onDetection })
  cbs.current = { onAlert, onSite, onDetection }

  const stop = useCallback(() => {
    const ws = wsRef.current
    wsRef.current = null
    if (ws && ws.readyState <= 1) { try { ws.close() } catch { /* already gone */ } }
    setPhase('idle'); setSeekProgress(null)
  }, [])

  const start = useCallback((opts) => {
    stop()
    setError(null)
    const ws = new WebSocket(liveUrl(opts))
    wsRef.current = ws
    setPhase('seeking')

    ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data)
      switch (m.type) {
        case 'hello':   setSimTime(opts.seekIso ?? m.seek ?? m.window.start); break
        case 'seeking': setSeekProgress({ done: 0, total: m.detections_to_replay }); break
        case 'seeking_progress': setSeekProgress({ done: m.done, total: m.total }); break
        case 'seeked':  setSeekProgress(null); setSimTime(m.sim_time); setPhase('streaming'); break
        case 'clock':   setSimTime(m.sim_time); break
        case 'stats':   setLiveStats(m); setSimTime(m.sim_time); break
        case 'detection':
          setSimTime(m.sim_time); setPhase('streaming')
          cbs.current.onDetection?.(m); break
        case 'alert':
          setSimTime(m.sim_time); setPhase('streaming')
          cbs.current.onDetection?.(m); cbs.current.onAlert?.(m.alert); break
        case 'registry_add':
          setSimTime(m.sim_time)
          cbs.current.onDetection?.(m); cbs.current.onSite?.(m.site); break
        case 'end':     setPhase('ended'); break
        case 'error':   setError(m.message); setPhase('error'); break
        default: break
      }
    }
    ws.onerror = () => { setError('WebSocket error'); setPhase('error') }
    ws.onclose = () => { if (wsRef.current === ws) { wsRef.current = null; setPhase('idle') } }
  }, [stop])

  const send = useCallback((msg) => {
    if (wsRef.current?.readyState === 1) wsRef.current.send(JSON.stringify(msg))
  }, [])

  useEffect(() => () => stop(), [stop])

  return { phase, seekProgress, simTime, liveStats, error, start, stop, send, setSimTime }
}
