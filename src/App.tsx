import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Eye,
  EyeOff,
  Lock,
  Maximize2,
  PictureInPicture2,
  Redo2,
  RotateCcw,
  Sparkles,
  Undo2,
  Unlock,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import {
  createDefaultParams,
  EXPRESSION_PRESETS,
  type CharacterId,
  type FaceTrackingConfig,
  type IPhoneBridgeStatus,
  type ParamId,
  type ParamValues,
  type PhysicsConfig,
  type RenderOptions,
  type RigCapabilities,
  type RigManifest,
  type SharedStudioControl,
  type TrackingMode,
  type TrackingSource,
  type TrackingTelemetry,
  type VowelPreset,
} from './types/live2d';
import {
  CHARACTER_PACKS,
  DEFAULT_CHARACTER_ID,
  findCharacterPack,
  getCharacterPack,
  getNextCharacterId,
  resolvePackCopy,
  resolvePropLabel,
} from './characters/registry';
import { parseRigManifest } from './characters/parseRig';
import { Live2DPhysicsEngine } from './engine/physics';
import { Live2DWebGLRenderer } from './engine/webglRenderer';
import { AudioLipSyncAnalyzer, WebcamFaceTracker } from './engine/faceTracker';
import { IPhoneVtsTracker } from './engine/iphoneTracker';
import { getSpeechEngine, type MouthShape } from './engine/speech';
import { TopToolbar } from './components/TopToolbar';
import { TrackingDock } from './components/TrackingDock';
import { InspectorPanel, type InspectorTab } from './components/InspectorPanel';
import { MobileStudioChrome, type MobileSheetId } from './components/MobileStudioChrome';
import { WorkshopShelf } from './components/WorkshopShelf';
import { CommandPalette } from './components/CommandPalette';
import { ShortcutHelpModal } from './components/ShortcutHelpModal';
import { useStudioExtras } from './components/studioI18nExtras';
import { useI18n } from './i18n/translations';
import { PetBridgeSocket, fetchPetStatus, requestClosePet, requestOpenPet, requestPetCommand, UNAVAILABLE_PET_STATUS } from './bridge/petBridgeClient';
import type { PetBridgeMessage, PetCommandAction, PetRuntimeStatus, PetSyncState } from './types/petBridge';

const IDLE_TELEMETRY: TrackingTelemetry = {
  active: false,
  fps: 0,
  faceDetected: false,
  confidence: 0,
  headYaw: 0,
  headPitch: 0,
  headRoll: 0,
  jawOpen: 0,
  eyeBlinkL: 0,
  eyeBlinkR: 0,
};

const INITIAL_IPHONE_STATUS: IPhoneBridgeStatus = {
  connected: false,
  receiving: false,
  iphoneIp: '',
  iphonePort: 21412,
  listenPort: 11125,
  pps: 0,
  pcIps: [],
  lastError: null,
};

const EMPTY_CAPABILITIES: RigCapabilities = {
  ledGlow: false,
  whaleTail: false,
  headFins: false,
  catEars: false,
  starryEyes: false,
};

const DEFAULT_PHYSICS_CONFIG: PhysicsConfig = {
  enabled: true,
  hairStiffness: 1.0,
  hairDamping: 0.72,
  eyeJellyIntensity: 1.15,
  clothIntensity: 1.15,
  earBounce: 1.1,
  breathEnabled: true,
  breathSpeed: 1.0,
  breathAmp: 1.0,
  autoBlink: true,
  blinkInterval: 3.4,
  ledPulse: true,
};

const IPHONE_IP_STORAGE_KEY = 'live2d-studio-iphone-ip';
const TRACKING_SOURCE_STORAGE_KEY = 'live2d-studio-tracking-source';
const MAX_HISTORY = 30;

const speechEngine = getSpeechEngine();
const speechMouth: MouthShape = { open: 0, form: 0.25, funnel: 0, pucker: 0 };
const petSpeechMouth: MouthShape = { open: 0, form: 0.25, funnel: 0, pucker: 0 };

interface HistorySnapshot {
  label: string;
  params: ParamValues;
  activeExpressionId: string;
  activeVowelId: VowelPreset['id'] | null;
  partStates: Record<string, { visible: boolean; opacity: number }>;
  physicsConfig: PhysicsConfig;
}

interface ToastState {
  id: number;
  message: string;
  canUndo?: boolean;
}

const UNINIT = Symbol('uninitialized');
function useLazyRef<T>(factory: () => T): React.MutableRefObject<T> {
  const ref = useRef<T | typeof UNINIT>(UNINIT);
  if (ref.current === UNINIT) {
    ref.current = factory();
  }
  return ref as React.MutableRefObject<T>;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function getIsMobileViewport(): boolean {
  if (typeof window === 'undefined') return false;
  return window.innerWidth < 1024;
}

function isLocalBridgeHost(): boolean {
  if (typeof window === 'undefined') return false;
  const host = window.location.hostname;
  return (
    host === 'localhost' ||
    host === '127.0.0.1' ||
    host === '::1' ||
    host.startsWith('192.168.') ||
    host.startsWith('10.') ||
    /^172\.(1[6-9]|2\d|3[01])\./.test(host)
  );
}

function clonePartStates(
  src: Record<string, { visible: boolean; opacity: number }>
): Record<string, { visible: boolean; opacity: number }> {
  const out: Record<string, { visible: boolean; opacity: number }> = {};
  for (const [k, v] of Object.entries(src)) {
    out[k] = { visible: v.visible, opacity: v.opacity };
  }
  return out;
}

function parseInitialQuery() {
  if (typeof window === 'undefined') {
    return {
      obsMode: false,
      charId: DEFAULT_CHARACTER_ID,
      mode: 'cursor' as TrackingMode,
      source: null as TrackingSource | null,
      zoom: null as number | null,
      panX: null as number | null,
      panY: null as number | null,
    };
  }
  const sp = new URLSearchParams(window.location.search);
  const obsMode = sp.get('obs') === '1' || sp.get('obs') === 'true';
  const matchedPack = findCharacterPack(sp.get('char') ?? undefined);
  const charId = matchedPack ? matchedPack.id : DEFAULT_CHARACTER_ID;
  const modeRaw = sp.get('mode');
  const mode: TrackingMode =
    modeRaw === 'demo' || modeRaw === 'webcam' || modeRaw === 'manual' || modeRaw === 'cursor'
      ? modeRaw
      : obsMode
        ? 'webcam'
        : 'cursor';
  const sourceRaw = sp.get('source');
  const source: TrackingSource | null =
    sourceRaw === 'webcam' ? 'webcam' : sourceRaw === 'iphone' ? 'iphone' : null;
  const z = parseFloat(sp.get('zoom') ?? '');
  const px = parseFloat(sp.get('panX') ?? '');
  const py = parseFloat(sp.get('panY') ?? '');
  return {
    obsMode,
    charId,
    mode,
    source,
    zoom: Number.isFinite(z) ? Math.max(0.55, Math.min(2.6, z)) : null,
    panX: Number.isFinite(px) ? Math.max(-0.8, Math.min(0.8, px)) : null,
    panY: Number.isFinite(py) ? Math.max(-0.8, Math.min(0.8, py)) : null,
  };
}

export function App() {
  const { locale, t } = useI18n();
  const extras = useStudioExtras(locale);
  const initialQueryRef = useLazyRef(parseInitialQuery);
  const isObsMode = initialQueryRef.current.obsMode;

  // Session state machine: targetCharacterId is the requested pack; shownCharacterId tracks loaded rig
  const [targetCharacterId, setTargetCharacterId] = useState<CharacterId>(
    initialQueryRef.current.charId
  );
  const [shownCharacterId, setShownCharacterId] = useState<CharacterId | null>(null);
  const [contextRestoreTick, setContextRestoreTick] = useState(0);

  const [isMobile, setIsMobile] = useState<boolean>(getIsMobileViewport);
  const [mobileSheet, setMobileSheet] = useState<MobileSheetId>(null);
  const [inspectorOpen, setInspectorOpen] = useState<boolean>(true);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('params');
  const [commandPaletteOpen, setCommandPaletteOpen] = useState<boolean>(false);
  const [shortcutsOpen, setShortcutsOpen] = useState<boolean>(false);
  const [theme, setTheme] = useState<'light' | 'dark'>('light');
  const [manifest, setManifest] = useState<RigManifest | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [trackingMode, setTrackingMode] = useState<TrackingMode>(initialQueryRef.current.mode);
  const [trackingSource, setTrackingSource] = useState<TrackingSource>(() => {
    if (initialQueryRef.current.source) return initialQueryRef.current.source;
    if (initialQueryRef.current.obsMode) return 'iphone';
    try {
      const saved = window.localStorage.getItem(TRACKING_SOURCE_STORAGE_KEY);
      if (saved === 'webcam' || saved === 'iphone') return saved;
    } catch {
      // ignore storage errors
    }
    return 'webcam';
  });
  const [iphoneBridgeAvailable, setIphoneBridgeAvailable] = useState<boolean | null>(null);
  const [iphoneStatus, setIphoneStatus] = useState<IPhoneBridgeStatus>(INITIAL_IPHONE_STATUS);
  const [iphoneIpInput, setIphoneIpInput] = useState<string>(() => {
    try {
      return window.localStorage.getItem(IPHONE_IP_STORAGE_KEY) ?? '';
    } catch {
      return '';
    }
  });
  const [iphonePortInput, setIphonePortInput] = useState<string>('21412');
  const [iphoneConnecting, setIphoneConnecting] = useState<boolean>(false);
  const [activeExpressionId, setActiveExpressionId] = useState<string>('default');
  const [activeVowelId, setActiveVowelId] = useState<VowelPreset['id'] | null>('REST');
  const [renderOptions, setRenderOptions] = useState<RenderOptions>(() => ({
    showMeshWireframe: false,
    showPivots: false,
    showBounds: false,
    backgroundStyle: initialQueryRef.current.obsMode ? 'transparent' : 'studio',
    zoom: initialQueryRef.current.zoom ?? (getIsMobileViewport() ? 1.18 : 0.88),
    panX: initialQueryRef.current.panX ?? 0,
    panY: initialQueryRef.current.panY ?? (getIsMobileViewport() ? -0.02 : -0.06),
  }));

  const [physicsConfig, setPhysicsConfig] = useState<PhysicsConfig>(() => ({
    ...DEFAULT_PHYSICS_CONFIG,
  }));

  const [trackingConfig, setTrackingConfig] = useState<FaceTrackingConfig>({
    mode: 'cursor',
    mirror: true,
    privacyMode: false,
    smoothing: 0.35,
    headSensitivity: 1.15,
    eyeSensitivity: 1.15,
    mouthSensitivity: 1.15,
    showLandmarks: true,
    audioLipSync: false,
  });

  const [partStates, setPartStates] = useState<Record<string, { visible: boolean; opacity: number }>>({});
  const [uiParams, setUiParams] = useState<ParamValues>(() => createDefaultParams());
  const [cameraStarting, setCameraStarting] = useState(false);
  const [audioActive, setAudioActive] = useState(false);
  const [toast, setToast] = useState<ToastState | null>(null);
  const [historyMeta, setHistoryMeta] = useState({ canUndo: false, canRedo: false });
  const [telemetry, setTelemetry] = useState<TrackingTelemetry>(IDLE_TELEMETRY);
  const [petStatus, setPetStatus] = useState<PetRuntimeStatus>(UNAVAILABLE_PET_STATUS);
  const [petBusy, setPetBusy] = useState(false);

  const stageRef = useRef<HTMLElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const desktopFpsSpanRef = useRef<HTMLSpanElement | null>(null);
  const mobileFpsSpanRef = useRef<HTMLSpanElement | null>(null);

  const rendererRef = useRef<Live2DWebGLRenderer | null>(null);
  const physicsRef = useLazyRef(() => new Live2DPhysicsEngine());
  const trackerRef = useLazyRef(() => new WebcamFaceTracker());
  const iphoneTrackerRef = useLazyRef(() => new IPhoneVtsTracker());
  const syncedControlRef = useRef<SharedStudioControl | null>(null);
  const lastAppliedCalibrateSeqRef = useRef<number>(0);
  const cameraStartRef = useRef<Promise<void> | null>(null);
  const audioRef = useLazyRef(() => new AudioLipSyncAnalyzer());
  const petSocketRef = useRef<PetBridgeSocket | null>(null);

  const manualParamsRef = useLazyRef(createDefaultParams);
  const workingParamsRef = useLazyRef(createDefaultParams);
  const targetExprRef = useRef<Partial<ParamValues> | null>(null);
  const liveParamsRef = useLazyRef(createDefaultParams);
  const cursorTargetRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const cursorSmoothRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const isDraggingRef = useRef(false);
  const dragStartRef = useRef({ x: 0, y: 0, panX: 0, panY: 0 });
  const touchGestureRef = useRef<{
    mode: 'none' | 'single' | 'pinch';
    startX: number;
    startY: number;
    startPanX: number;
    startPanY: number;
    startDist: number;
    startZoom: number;
    lastTapTime: number;
  }>({
    mode: 'none',
    startX: 0,
    startY: 0,
    startPanX: 0,
    startPanY: 0,
    startDist: 1,
    startZoom: 1,
    lastTapTime: 0,
  });

  const sheetAutoOffsetRef = useRef({ panY: 0, zoomAdd: 0 });
  const mockTrackingRef = useRef<{
    enabled: boolean;
    params: Partial<ParamValues>;
    telemetry: TrackingTelemetry;
    landmarks: Array<{ x: number; y: number; z: number }>;
  } | null>(null);

  const undoStackRef = useRef<HistorySnapshot[]>([]);
  const redoStackRef = useRef<HistorySnapshot[]>([]);
  const toastTimerRef = useRef<number | undefined>(undefined);
  const toastIdRef = useRef(0);

  const isMobileRef = useRef(isMobile);
  isMobileRef.current = isMobile;
  const mobileSheetRef = useRef(mobileSheet);
  mobileSheetRef.current = mobileSheet;
  const trackingModeRef = useRef(trackingMode);
  trackingModeRef.current = trackingMode;
  const targetCharacterIdRef = useRef(targetCharacterId);
  targetCharacterIdRef.current = targetCharacterId;
  const trackingSourceRef = useRef(trackingSource);
  trackingSourceRef.current = trackingSource;
  const iphoneStatusRef = useRef(iphoneStatus);
  iphoneStatusRef.current = iphoneStatus;
  const physicsConfigRef = useRef(physicsConfig);
  physicsConfigRef.current = physicsConfig;
  const trackingConfigRef = useRef(trackingConfig);
  trackingConfigRef.current = trackingConfig;
  const renderOptionsRef = useRef(renderOptions);
  renderOptionsRef.current = renderOptions;
  const audioActiveRef = useRef(audioActive);
  audioActiveRef.current = audioActive;
  const petStatusRef = useRef(petStatus);
  petStatusRef.current = petStatus;
  const petOpenRef = useRef(petStatus.open);
  petOpenRef.current = petStatus.open;
  const suppressNextCharSyncRef = useRef(false);
  const prevPetOpenForSyncRef = useRef(false);
  const partStatesRef = useRef(partStates);
  partStatesRef.current = partStates;
  const activeExpressionRef = useRef(activeExpressionId);
  activeExpressionRef.current = activeExpressionId;
  const activeVowelRef = useRef(activeVowelId);
  activeVowelRef.current = activeVowelId;

  const activePack = useMemo(() => getCharacterPack(targetCharacterId), [targetCharacterId]);
  const activeCopy = useMemo(() => resolvePackCopy(activePack, locale), [activePack, locale]);
  const capabilities = manifest?.capabilities ?? EMPTY_CAPABILITIES;
  const isInitialLoading = shownCharacterId === null && loadError === null;
  const isSwitchingCharacter = shownCharacterId !== null && targetCharacterId !== shownCharacterId;

  const showToast = useCallback((message: string, opts?: { canUndo?: boolean }) => {
    window.clearTimeout(toastTimerRef.current);
    const id = ++toastIdRef.current;
    setToast({ id, message, canUndo: opts?.canUndo });
    toastTimerRef.current = window.setTimeout(() => {
      setToast((cur) => (cur?.id === id ? null : cur));
    }, opts?.canUndo ? 4200 : 2400);
  }, []);

  const syncHistoryMeta = useCallback(() => {
    setHistoryMeta({
      canUndo: undoStackRef.current.length > 0,
      canRedo: redoStackRef.current.length > 0,
    });
  }, []);

  const captureHistorySnapshot = useCallback((label: string): HistorySnapshot => {
    return {
      label,
      params: { ...manualParamsRef.current },
      activeExpressionId: activeExpressionRef.current,
      activeVowelId: activeVowelRef.current,
      partStates: clonePartStates(partStatesRef.current),
      physicsConfig: { ...physicsConfigRef.current },
    };
  }, [manualParamsRef]);

  const pushHistory = useCallback(
    (label: string) => {
      undoStackRef.current.push(captureHistorySnapshot(label));
      if (undoStackRef.current.length > MAX_HISTORY) {
        undoStackRef.current.shift();
      }
      redoStackRef.current = [];
      syncHistoryMeta();
    },
    [captureHistorySnapshot, syncHistoryMeta]
  );

  const applyHistorySnapshot = useCallback((snap: HistorySnapshot) => {
    targetExprRef.current = null;
    manualParamsRef.current = { ...snap.params };
    setUiParams({ ...snap.params });
    setActiveExpressionId(snap.activeExpressionId);
    setActiveVowelId(snap.activeVowelId);
    setPartStates(clonePartStates(snap.partStates));
    setPhysicsConfig({ ...snap.physicsConfig });
  }, [manualParamsRef]);

  const handleUndo = useCallback(() => {
    const prev = undoStackRef.current.pop();
    if (!prev) {
      showToast(t.nothingToUndo);
      return;
    }
    redoStackRef.current.push(captureHistorySnapshot(prev.label));
    applyHistorySnapshot(prev);
    syncHistoryMeta();
    showToast(`${t.toastUndone}: ${prev.label}`);
  }, [applyHistorySnapshot, captureHistorySnapshot, showToast, syncHistoryMeta, t.nothingToUndo, t.toastUndone]);

  const handleRedo = useCallback(() => {
    const next = redoStackRef.current.pop();
    if (!next) {
      showToast(t.nothingToRedo);
      return;
    }
    undoStackRef.current.push(captureHistorySnapshot(next.label));
    applyHistorySnapshot(next);
    syncHistoryMeta();
    showToast(`${t.toastRedone}: ${next.label}`);
  }, [applyHistorySnapshot, captureHistorySnapshot, showToast, syncHistoryMeta, t.nothingToRedo, t.toastRedone]);

  const buildPetSyncState = useCallback(
    (overrides?: Partial<PetSyncState>): PetSyncState => ({
      characterId: targetCharacterId,
      characters: CHARACTER_PACKS.map((c) => ({
        id: c.id,
        name: resolvePackCopy(c, locale).name,
        rigUrl: c.rigUrl,
      })),
      trackingMode,
      activeExpressionId,
      trackingConfig,
      physicsConfig,
      partStates,
      manualParams: { ...manualParamsRef.current },
      ...overrides,
    }),
    [
      activeExpressionId,
      locale,
      manualParamsRef,
      partStates,
      physicsConfig,
      targetCharacterId,
      trackingConfig,
      trackingMode,
    ]
  );

  useEffect(() => {
    if (isObsMode) return;
    let cancelled = false;

    void fetchPetStatus().then((status) => {
      if (cancelled || !status.available) return;
      setPetStatus(status);
      if (status.open) {
        const matched = findCharacterPack(status.characterId);
        if (matched && matched.id !== targetCharacterIdRef.current) {
          suppressNextCharSyncRef.current = true;
          setTargetCharacterId(matched.id);
        }
        if (status.webcamActive) {
          setTrackingMode('webcam');
        }
      }

      const sock = new PetBridgeSocket('studio', (msg: PetBridgeMessage) => {
        if (msg.type === 'pet:status') {
          const prev = petStatusRef.current;
          setPetStatus(msg.status);
          if (prev.open && !msg.status.open) {
            setTelemetry(IDLE_TELEMETRY);
          } else if (msg.status.open && prev.webcamActive !== msg.status.webcamActive) {
            if (msg.status.webcamActive) {
              setTrackingMode('webcam');
            } else {
              setTelemetry(IDLE_TELEMETRY);
              if (trackingModeRef.current === 'webcam') {
                setTrackingMode('cursor');
              }
            }
          }
        } else if (msg.type === 'pet:character-changed') {
          const matched = findCharacterPack(msg.characterId);
          if (matched && matched.id !== targetCharacterIdRef.current) {
            suppressNextCharSyncRef.current = true;
            setTargetCharacterId(matched.id);
          }
        } else if (msg.type === 'pet:telemetry') {
          if (petOpenRef.current) {
            setTelemetry(msg.telemetry);
          }
        }
      });
      petSocketRef.current = sock;
    });

    return () => {
      cancelled = true;
      petSocketRef.current?.dispose();
      petSocketRef.current = null;
    };
  }, [isObsMode]);

  useEffect(() => {
    const wasOpen = prevPetOpenForSyncRef.current;
    prevPetOpenForSyncRef.current = petStatus.open;
    if (!petStatus.open || !wasOpen || !petSocketRef.current) return;
    if (suppressNextCharSyncRef.current) {
      suppressNextCharSyncRef.current = false;
      return;
    }
    petSocketRef.current.send({
      type: 'state:sync',
      state: buildPetSyncState(),
    });
  }, [
    activeExpressionId,
    buildPetSyncState,
    partStates,
    petStatus.open,
    physicsConfig,
    targetCharacterId,
    trackingConfig,
    trackingMode,
  ]);

  useEffect(() => {
    if (!petStatus.open) return;
    let lastTs = performance.now();
    const timer = window.setInterval(() => {
      const now = performance.now();
      const dt = Math.min((now - lastTs) / 1000, 0.08);
      lastTs = now;
      if (speechEngine.sampleMouth(petSpeechMouth, dt)) {
        petSocketRef.current?.send({
          type: 'frame:params',
          frame: {
            source: 'speech',
            mouthOnly: true,
            params: {
              ParamMouthOpenY: petSpeechMouth.open,
              ParamMouthForm: petSpeechMouth.form,
              ParamMouthFunnel: petSpeechMouth.funnel,
              ParamMouthPucker: petSpeechMouth.pucker,
            },
            ts: Date.now(),
          },
        });
      }
    }, 33);
    return () => window.clearInterval(timer);
  }, [petStatus.open]);

  // Responsive breakpoint listener (switches cleanly between desktop >=1024px & mobile <1024px)
  useEffect(() => {
    const mq = window.matchMedia('(max-width: 1023px)');
    const onChange = (e: MediaQueryListEvent) => {
      setIsMobile(e.matches);
      setRenderOptions((p) => ({
        ...p,
        zoom: e.matches ? 1.18 : 0.88,
        panX: 0,
        panY: e.matches ? -0.02 : -0.06,
      }));
    };
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  // Pure native Alpha transparent background when opened inside OBS Browser Source (?obs=1)
  useEffect(() => {
    if (!isObsMode) return;
    document.documentElement.style.background = 'transparent';
    document.body.style.background = 'transparent';
    const root = document.getElementById('root');
    if (root) root.style.background = 'transparent';
  }, [isObsMode]);

  // Initialize persistent WebGL2 renderer once (with context-loss recovery)
  useEffect(() => {
    if (canvasRef.current && !rendererRef.current) {
      try {
        rendererRef.current = new Live2DWebGLRenderer(canvasRef.current, {
          onContextRestored: () => {
            setContextRestoreTick((n) => n + 1);
          },
        });
      } catch (err) {
        setLoadError(err instanceof Error ? err.message : String(err));
      }
    }
    return () => {
      window.clearTimeout(toastTimerRef.current);
      rendererRef.current?.dispose();
      rendererRef.current = null;
      cameraStartRef.current = null;
      trackerRef.current.stop();
      audioRef.current.stop();
      speechEngine.stop();
    };
  }, [audioRef, trackerRef]);

  // Keep browser document.title synced with active character pack & locale
  useEffect(() => {
    document.title = activeCopy.studioTitle;
  }, [activeCopy.studioTitle]);

  // Load or hot-swap active Live2D character rig
  useEffect(() => {
    let cancelled = false;
    const pack = getCharacterPack(targetCharacterId);

    async function loadCharacter() {
      setLoadError(null);
      try {
        const res = await fetch(pack.rigUrl);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const rawJson: unknown = await res.json();
        const data = parseRigManifest(rawJson, pack.id);
        if (cancelled) return;

        const initialParts: Record<string, { visible: boolean; opacity: number }> = {};
        for (const p of data.parts) {
          initialParts[p.id] = { visible: p.visible, opacity: p.opacity };
        }
        if (isObsMode && syncedControlRef.current?.partVisibility) {
          for (const [partId, visible] of Object.entries(syncedControlRef.current.partVisibility)) {
            if (initialParts[partId]) {
              initialParts[partId] = { ...initialParts[partId], visible };
            }
          }
        }

        if (rendererRef.current) {
          await rendererRef.current.loadRig(data, pack.render);
          if (cancelled) return;
          rendererRef.current.updatePartState(initialParts);
        }

        if (!cancelled) {
          setManifest(data);
          setPartStates(initialParts);
          physicsRef.current.reset();
          undoStackRef.current = [];
          redoStackRef.current = [];
          syncHistoryMeta();
          setShownCharacterId(pack.id);
        }
      } catch (err) {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : String(err));
        }
      }
    }
    void loadCharacter();
    return () => {
      cancelled = true;
    };
  }, [contextRestoreTick, isObsMode, physicsRef, syncHistoryMeta, targetCharacterId]);

  useEffect(() => {
    rendererRef.current?.updatePartState(partStates);
  }, [partStates]);

  // Mouse pointer look-at on desktop (touch devices drive cursorTarget directly from canvas touch handlers)
  useEffect(() => {
    const onPointerMove = (e: PointerEvent) => {
      if (e.pointerType === 'touch') return;
      const nx = (e.clientX / window.innerWidth) * 2 - 1;
      const ny = -((e.clientY / window.innerHeight) * 2 - 1);
      cursorTargetRef.current = {
        x: Math.max(-1, Math.min(1, nx)),
        y: Math.max(-1, Math.min(1, ny)),
      };
    };
    window.addEventListener('pointermove', onPointerMove);
    return () => window.removeEventListener('pointermove', onPointerMove);
  }, []);

  // Optional showcase demo bridge (inert unless explicitly invoked)
  useEffect(() => {
    const win = window as unknown as Record<string, unknown>;
    win.__studioDemo = {
      setMockTracking: (
        payload: {
          enabled: boolean;
          params?: Partial<ParamValues>;
          telemetry?: TrackingTelemetry;
          landmarks?: Array<{ x: number; y: number; z: number }>;
        } | null
      ) => {
        if (!payload || !payload.enabled) {
          mockTrackingRef.current = null;
          setTelemetry((prev) => ({ ...prev, active: false, faceDetected: false, fps: 0 }));
          return;
        }
        mockTrackingRef.current = {
          enabled: true,
          params: payload.params ?? {},
          telemetry: payload.telemetry ?? {
            active: true,
            fps: 30,
            faceDetected: true,
            confidence: 0.98,
            headYaw: 0,
            headPitch: 0,
            headRoll: 0,
            jawOpen: 0,
            eyeBlinkL: 0,
            eyeBlinkR: 0,
          },
          landmarks: payload.landmarks ?? [],
        };
        setTrackingMode('webcam');
        setTrackingConfig((c) => ({ ...c, privacyMode: true, showLandmarks: true }));
      },
      setRenderView: (zoom: number, panX = 0, panY = -0.06) => {
        setRenderOptions((p) => ({ ...p, zoom, panX, panY }));
      },
      setCursorTarget: (x: number, y: number) => {
        cursorTargetRef.current = { x, y };
      },
    };
    return () => {
      delete win.__studioDemo;
    };
  }, []);

  const drawLandmarksOverlay = useCallback(
    (landmarks: Array<{ x: number; y: number; z: number }>, privacyMode: boolean) => {
      const cv = overlayCanvasRef.current;
      if (!cv) return;
      const ctx = cv.getContext('2d');
      if (!ctx) return;
      ctx.clearRect(0, 0, cv.width, cv.height);
      if (!landmarks.length) return;

      const drawContour = (indices: number[], color: string, lineWidth: number, closed = false) => {
        ctx.beginPath();
        let started = false;
        for (const idx of indices) {
          const lm = landmarks[idx];
          if (!lm) continue;
          const x = lm.x * cv.width;
          const y = lm.y * cv.height;
          if (!started) {
            ctx.moveTo(x, y);
            started = true;
          } else {
            ctx.lineTo(x, y);
          }
        }
        if (closed) ctx.closePath();
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.stroke();
      };

      if (privacyMode) {
        const faceOval = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
        const leftEye = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7];
        const rightEye = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382];
        const leftBrow = [70, 63, 105, 66, 107];
        const rightBrow = [300, 293, 334, 296, 336];
        const outerLip = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146];
        const noseBridge = [168, 6, 197, 195, 5, 4, 1];

        drawContour(faceOval, 'rgba(95, 211, 243, 0.45)', 1.2, true);
        drawContour(leftBrow, 'rgba(118, 204, 248, 0.85)', 1.5, false);
        drawContour(rightBrow, 'rgba(118, 204, 248, 0.85)', 1.5, false);
        drawContour(leftEye, 'rgba(110, 242, 76, 0.92)', 1.4, true);
        drawContour(rightEye, 'rgba(110, 242, 76, 0.92)', 1.4, true);
        drawContour(outerLip, 'rgba(95, 211, 243, 0.9)', 1.4, true);
        drawContour(noseBridge, 'rgba(95, 211, 243, 0.55)', 1.1, false);
      }

      ctx.fillStyle = privacyMode ? 'rgba(95, 211, 243, 0.5)' : 'rgba(95, 211, 243, 0.78)';
      const step = privacyMode ? 4 : 3;
      for (let i = 0; i < landmarks.length; i += step) {
        const lm = landmarks[i];
        ctx.beginPath();
        ctx.arc(lm.x * cv.width, lm.y * cv.height, privacyMode ? 1.1 : 1.2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = '#6EF24C';
      const keyIndices = [33, 133, 159, 145, 362, 263, 386, 374, 13, 14, 61, 291, 1, 468, 473];
      for (const idx of keyIndices) {
        const lm = landmarks[idx];
        if (!lm) continue;
        ctx.beginPath();
        ctx.arc(lm.x * cv.width, lm.y * cv.height, privacyMode ? 2.4 : 2.1, 0, Math.PI * 2);
        ctx.fill();
      }
    },
    []
  );

  // Main 60-120 FPS animation loop (zero per-frame React FPS state re-renders, zero working-object alloc)
  useEffect(() => {
    let rafId = 0;
    let lastTime = performance.now();
    let uiSyncAccum = 0;
    let lastDetectedState = false;
    let fpsFrames = 0;
    let fpsTimer = performance.now();

    const frame = (now: number) => {
      rafId = requestAnimationFrame(frame);
      const dt = Math.min((now - lastTime) / 1000, 0.05);
      lastTime = now;

      fpsFrames++;
      if (now - fpsTimer >= 600) {
        const fpsVal = String(Math.round((fpsFrames * 1000) / (now - fpsTimer)));
        if (desktopFpsSpanRef.current) desktopFpsSpanRef.current.textContent = fpsVal;
        if (mobileFpsSpanRef.current) mobileFpsSpanRef.current.textContent = fpsVal;
        fpsFrames = 0;
        fpsTimer = now;
      }

      if (targetExprRef.current) {
        const alpha = 1 - Math.exp(-11 * dt);
        let maxDiff = 0;
        for (const [k, targetVal] of Object.entries(targetExprRef.current)) {
          const id = k as ParamId;
          const cur = manualParamsRef.current[id];
          const next = lerp(cur, targetVal as number, alpha);
          manualParamsRef.current[id] = next;
          maxDiff = Math.max(maxDiff, Math.abs(next - (targetVal as number)));
        }
        if (maxDiff < 0.004) {
          for (const [k, targetVal] of Object.entries(targetExprRef.current)) {
            manualParamsRef.current[k as ParamId] = targetVal as number;
          }
          targetExprRef.current = null;
        }
      }

      const mode = trackingModeRef.current;
      const working = workingParamsRef.current;
      Object.assign(working, manualParamsRef.current);
      let allowAutoBlink = true;

      if (mode === 'cursor') {
        const cAlpha = 1 - Math.exp(-8.5 * dt);
        cursorSmoothRef.current.x = lerp(cursorSmoothRef.current.x, cursorTargetRef.current.x, cAlpha);
        cursorSmoothRef.current.y = lerp(cursorSmoothRef.current.y, cursorTargetRef.current.y, cAlpha);
        const cx = cursorSmoothRef.current.x;
        const cy = cursorSmoothRef.current.y;

        working.ParamAngleX = cx * 24;
        working.ParamAngleY = cy * 18;
        working.ParamAngleZ = cx * -7.5;
        working.ParamBodyAngleX = cx * 9.5;
        working.ParamBodyAngleY = cy * 4.5;
        working.ParamBodyAngleZ = cx * -5.5;
        working.ParamEyeBallX = cx * 0.88;
        working.ParamEyeBallY = cy * 0.75;
        working.ParamArmL = -cx * 0.14 + cy * 0.08;
        working.ParamArmR = cx * 0.14 + cy * 0.08;
      } else if (mode === 'demo') {
        const tSec = now / 1000;
        working.ParamAngleX = Math.sin(tSec * 0.92) * 16 + Math.sin(tSec * 0.37) * 4;
        working.ParamAngleY = Math.sin(tSec * 1.2) * 8;
        working.ParamAngleZ = Math.cos(tSec * 0.78) * 7.5;
        working.ParamBodyAngleX = Math.sin(tSec * 0.92 - 0.35) * 7.5;
        working.ParamBodyAngleY = Math.sin(tSec * 1.2 - 0.4) * 3.5;
        working.ParamBodyAngleZ = Math.cos(tSec * 0.78 - 0.32) * 5.2;
        working.ParamArmL = Math.sin(tSec * 1.15) * 0.2;
        working.ParamArmR = Math.sin(tSec * 1.15 + 0.6) * 0.2;
        working.ParamEyeBallX = Math.sin(tSec * 1.35) * 0.7;
        working.ParamEyeBallY = Math.sin(tSec * 0.85) * 0.32;
        const talkGate = Math.max(0, Math.sin(tSec * 0.85));
        const syllable = Math.max(0, Math.sin(tSec * 5.2) * 0.5 + 0.5) * talkGate;
        working.ParamMouthOpenY = Math.max(working.ParamMouthOpenY, syllable * 0.68);
        working.ParamMouthFunnel = Math.max(working.ParamMouthFunnel, Math.max(0, Math.cos(tSec * 2.1)) * 0.4 * talkGate);
        working.ParamMouthForm = lerp(working.ParamMouthForm, 0.35 + Math.sin(tSec * 1.7) * 0.5, talkGate * 0.6);
      }

      let latestTelemetry: TrackingTelemetry | null = null;
      const useIphoneNow =
        iphoneTrackerRef.current.isReceiving() &&
        (isObsMode || (mode === 'webcam' && trackingSourceRef.current === 'iphone'));
      const iphoneWaiting =
        !isObsMode &&
        mode === 'webcam' &&
        trackingSourceRef.current === 'iphone' &&
        iphoneStatusRef.current.connected;

      if (mode === 'webcam' && mockTrackingRef.current?.enabled) {
        const mock = mockTrackingRef.current;
        latestTelemetry = mock.telemetry;
        allowAutoBlink = false;
        Object.assign(working, mock.params);
        drawLandmarksOverlay(mock.landmarks, trackingConfigRef.current.privacyMode);
      } else if (useIphoneNow || iphoneWaiting) {
        const { params: tracked, telemetry: tel } = iphoneTrackerRef.current.step(
          trackingConfigRef.current
        );
        latestTelemetry = tel;
        if (tracked && tel.faceDetected) {
          allowAutoBlink = false;
          const baseCheek = working.ParamCheek;
          Object.assign(working, tracked);
          working.ParamCheek = Math.max(baseCheek, tracked.ParamCheek ?? 0);
        }
      } else if (mode === 'webcam' && trackerRef.current.isRunning()) {
        const { params: tracked, telemetry: tel } = trackerRef.current.step(
          trackingConfigRef.current
        );
        latestTelemetry = tel;
        if (tracked && tel.faceDetected) {
          allowAutoBlink = false;
          Object.assign(working, tracked);
        }
        drawLandmarksOverlay(
          trackerRef.current.getLandmarks(),
          trackingConfigRef.current.privacyMode
        );
      }

      if (audioActiveRef.current) {
        const lip = audioRef.current.getMouthOpen();
        if (lip > 0.03) {
          working.ParamMouthOpenY = Math.max(working.ParamMouthOpenY, lip);
        }
      }

      const isPetOpen = petOpenRef.current;

      // Speech synthesis viseme override takes priority over face/audio/manual mouth values
      if (!isPetOpen && speechEngine.sampleMouth(speechMouth, dt)) {
        working.ParamMouthOpenY = speechMouth.open;
        working.ParamMouthForm = speechMouth.form;
        working.ParamMouthFunnel = speechMouth.funnel;
        working.ParamMouthPucker = speechMouth.pucker;
      }

      if (isPetOpen) {
        uiSyncAccum += dt;
        if (uiSyncAccum >= 0.08) {
          uiSyncAccum = 0;
          setUiParams({ ...manualParamsRef.current });
        }
        return;
      }

      const finalParams = physicsRef.current.update(
        dt,
        working,
        physicsConfigRef.current,
        allowAutoBlink
      );
      liveParamsRef.current = finalParams;

      const sheetOpen = isMobileRef.current && mobileSheetRef.current !== null;
      const targetPanYOffset = sheetOpen
        ? mobileSheetRef.current === 'expr' || mobileSheetRef.current === 'params'
          ? 0.1
          : 0.08
        : 0;
      const camAlpha = 1 - Math.exp(-9 * dt);
      sheetAutoOffsetRef.current.panY = lerp(sheetAutoOffsetRef.current.panY, targetPanYOffset, camAlpha);

      const baseOpts = renderOptionsRef.current;
      const effectiveOpts: RenderOptions =
        sheetOpen || Math.abs(sheetAutoOffsetRef.current.panY) > 0.002
          ? {
              ...baseOpts,
              zoom: baseOpts.zoom + sheetAutoOffsetRef.current.zoomAdd,
              panY: baseOpts.panY + sheetAutoOffsetRef.current.panY,
            }
          : baseOpts;

      rendererRef.current?.render(finalParams, effectiveOpts);

      uiSyncAccum += dt;
      const detectedChanged =
        latestTelemetry !== null && latestTelemetry.faceDetected !== lastDetectedState;
      if (uiSyncAccum >= 0.066 || detectedChanged) {
        if (uiSyncAccum >= 0.066) {
          uiSyncAccum = 0;
          setUiParams({ ...finalParams });
        }
        if (latestTelemetry) {
          lastDetectedState = latestTelemetry.faceDetected;
          setTelemetry(latestTelemetry);
        }
      }
    };

    rafId = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(rafId);
  }, [audioRef, drawLandmarksOverlay, iphoneTrackerRef, isObsMode, liveParamsRef, manualParamsRef, physicsRef, trackerRef, workingParamsRef]);

  const clearCamera = useCallback(() => {
    cameraStartRef.current = null;
    trackerRef.current.stop();
    setCameraStarting(false);
  }, [trackerRef]);

  const showCameraError = useCallback((err: unknown) => {
    const error = err instanceof Error ? err.message : t.toastCameraFailed;
    setTelemetry({ ...IDLE_TELEMETRY, error });
    showToast(t.toastCameraFailed);
  }, [showToast, t.toastCameraFailed]);

  useEffect(() => {
    const video = videoRef.current;
    const tracker = trackerRef.current;
    if (!video || (!tracker.isRunning() && !cameraStartRef.current)) return;
    void tracker.attachVideo(video).catch((err: unknown) => {
      if (videoRef.current !== video) return;
      clearCamera();
      showCameraError(err);
    });
  }, [isMobile, clearCamera, showCameraError, trackerRef]);

  const startWebcam = useCallback(async () => {
    const video = videoRef.current;
    if (!video || cameraStartRef.current) return;
    const tracker = trackerRef.current;
    const start = tracker.start(video, t.cameraUnsupported);
    cameraStartRef.current = start;
    setCameraStarting(true);
    setTelemetry((prev) => ({ ...prev, error: undefined }));
    try {
      await start;
      if (cameraStartRef.current !== start || !tracker.isRunning()) return;
      setTrackingMode('webcam');
      setTelemetry((prev) => ({ ...prev, active: true, error: undefined }));
      showToast(t.toastTrackingOn);
    } catch (err) {
      if (cameraStartRef.current === start) showCameraError(err);
    } finally {
      if (cameraStartRef.current === start) {
        cameraStartRef.current = null;
        setCameraStarting(false);
      }
    }
  }, [showCameraError, showToast, t.cameraUnsupported, t.toastTrackingOn, trackerRef]);

  const stopWebcam = useCallback((nextMode: TrackingMode = 'cursor') => {
    clearCamera();
    setTelemetry(IDLE_TELEMETRY);
    setTrackingMode(nextMode);
    showToast(t.toastTrackingOff);
  }, [clearCamera, showToast, t.toastTrackingOff]);

  const handleToggleCamera = useCallback(() => {
    if (petOpenRef.current) {
      const nextStop = petStatusRef.current.webcamActive;
      petSocketRef.current?.send({
        type: 'tracking:command',
        action: nextStop ? 'stop-webcam' : 'start-webcam',
      });
      if (!nextStop) {
        setTrackingMode('webcam');
      } else if (trackingModeRef.current === 'webcam') {
        setTrackingMode('cursor');
      }
      return;
    }
    if (trackerRef.current.isRunning()) {
      stopWebcam();
    } else {
      void startWebcam();
    }
  }, [startWebcam, stopWebcam, trackerRef]);

  const pushSharedControl = useCallback(
    (patch: Partial<SharedStudioControl>) => {
      if (isObsMode) return;
      void iphoneTrackerRef.current.pushControl(patch);
    },
    [iphoneTrackerRef, isObsMode]
  );

  const handleSelectCharacter = useCallback(
    (id: CharacterId) => {
      if (id === targetCharacterId) return;
      setTargetCharacterId(id);
      pushSharedControl({ characterId: id });
      const nextCopy = resolvePackCopy(getCharacterPack(id), locale);
      showToast(`${t.characterSwitched} ${nextCopy.name}`);
    },
    [locale, pushSharedControl, showToast, t.characterSwitched, targetCharacterId]
  );

  const handleChangeRenderOptions = useCallback((patch: Partial<RenderOptions>) => {
    setRenderOptions((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleToggleTheme = useCallback(() => {
    setTheme((prev) => (prev === 'light' ? 'dark' : 'light'));
  }, []);

  const handleChangeTrackingConfig = useCallback(
    (patch: Partial<FaceTrackingConfig>) => {
      setTrackingConfig((c) => {
        const next = { ...c, ...patch };
        pushSharedControl({ trackingConfig: next });
        return next;
      });
    },
    [pushSharedControl]
  );

  const handleChangePartState = useCallback(
    (id: string, patch: { visible?: boolean; opacity?: number }) => {
      setPartStates((prev) => {
        const nextPart = { ...(prev[id] ?? { visible: true, opacity: 1 }), ...patch };
        if (typeof patch.visible === 'boolean') {
          pushSharedControl({ partVisibility: { [id]: nextPart.visible } });
        }
        return { ...prev, [id]: nextPart };
      });
    },
    [pushSharedControl]
  );

  const handleTogglePartGroup = useCallback(
    (groupLabel: string, partIds: string[], visible: boolean) => {
      pushHistory(groupLabel);
      const visPatch: Record<string, boolean> = {};
      setPartStates((prev) => {
        const next = { ...prev };
        for (const id of partIds) {
          next[id] = { ...(next[id] ?? { visible: true, opacity: 1 }), visible };
          visPatch[id] = visible;
        }
        return next;
      });
      pushSharedControl({ partVisibility: visPatch });
      showToast(`${visible ? extras.toastGroupShown : extras.toastGroupHidden}: ${groupLabel}`, { canUndo: true });
    },
    [extras.toastGroupHidden, extras.toastGroupShown, pushHistory, pushSharedControl, showToast]
  );

  const handleToggleProp = useCallback(
    (propId: string) => {
      const prop = activePack.props.find((p) => p.id === propId);
      const label = prop ? resolvePropLabel(prop, locale) : propId;
      const curVisible = !!partStatesRef.current[propId]?.visible;
      const nextVisible = !curVisible;
      pushHistory(label);

      const visPatch: Record<string, boolean> = { [propId]: nextVisible };
      if (prop?.alsoShowsParts) {
        for (const extraId of prop.alsoShowsParts) {
          visPatch[extraId] = nextVisible;
        }
      }

      setPartStates((prev) => {
        const next = { ...prev };
        for (const [id, vis] of Object.entries(visPatch)) {
          next[id] = { ...(next[id] ?? { visible: false, opacity: 1 }), visible: vis };
        }
        // Recompute mutually hidden base parts across all currently active character props
        const controlledHidden = new Set<string>();
        const activeHidden = new Set<string>();
        for (const spec of activePack.props) {
          if (!spec.hidesParts) continue;
          const isOn = !!next[spec.id]?.visible;
          for (const hid of spec.hidesParts) {
            controlledHidden.add(hid);
            if (isOn) activeHidden.add(hid);
          }
        }
        for (const hid of controlledHidden) {
          const vis = !activeHidden.has(hid);
          next[hid] = { ...(next[hid] ?? { visible: true, opacity: 1 }), visible: vis };
          visPatch[hid] = vis;
        }
        return next;
      });

      if (prop?.poseParams) {
        const neutral = EXPRESSION_PRESETS[0]?.params ?? {};
        const nextExpr = nextVisible ? { ...neutral, ...prop.poseParams } : { ...neutral };
        targetExprRef.current = nextExpr;
        setActiveExpressionId(nextVisible ? propId : 'neutral');
        setActiveVowelId(null);
        if (petOpenRef.current) {
          for (const [k, v] of Object.entries(nextExpr)) {
            if (typeof v === 'number') manualParamsRef.current[k as ParamId] = v;
          }
        }
      }

      pushSharedControl({ partVisibility: visPatch });
      showToast(
        `${nextVisible ? extras.toastPropEnabled : extras.toastPropDisabled}: ${prop ? `${prop.icon} ` : ''}${label}`,
        { canUndo: true }
      );
    },
    [activePack.props, extras.toastPropDisabled, extras.toastPropEnabled, locale, manualParamsRef, pushHistory, pushSharedControl, showToast]
  );

  const handleToggleAllProps = useCallback(
    (visible: boolean) => {
      if (activePack.props.length === 0) return;
      pushHistory(extras.propsTitle);
      const visPatch: Record<string, boolean> = {};
      setPartStates((prev) => {
        const next = { ...prev };
        const controlledHidden = new Set<string>();
        for (const prop of activePack.props) {
          next[prop.id] = { ...(next[prop.id] ?? { visible: false, opacity: 1 }), visible };
          visPatch[prop.id] = visible;
          if (prop.hidesParts) {
            for (const hid of prop.hidesParts) controlledHidden.add(hid);
          }
        }
        for (const hid of controlledHidden) {
          const hidVis = !visible;
          next[hid] = { ...(next[hid] ?? { visible: true, opacity: 1 }), visible: hidVis };
          visPatch[hid] = hidVis;
        }
        return next;
      });
      if (!visible) {
        const neutral = EXPRESSION_PRESETS[0]?.params ?? {};
        targetExprRef.current = { ...neutral };
        setActiveExpressionId('neutral');
      }
      pushSharedControl({ partVisibility: visPatch });
      showToast(visible ? extras.toastPropsAllOn : extras.toastPropsAllOff, { canUndo: true });
    },
    [activePack.props, extras.propsTitle, extras.toastPropsAllOff, extras.toastPropsAllOn, pushHistory, pushSharedControl, showToast]
  );

  const handleResetParts = useCallback(() => {
    if (!manifest) return;
    pushHistory(extras.resetLayers);
    const resetMap: Record<string, { visible: boolean; opacity: number }> = {};
    const visPatch: Record<string, boolean> = {};
    for (const p of manifest.parts) {
      resetMap[p.id] = { visible: p.visible, opacity: p.opacity };
      visPatch[p.id] = p.visible;
    }
    setPartStates(resetMap);
    pushSharedControl({ partVisibility: visPatch });
    showToast(extras.toastLayersReset, { canUndo: true });
  }, [extras.resetLayers, extras.toastLayersReset, manifest, pushHistory, pushSharedControl, showToast]);

  const handleChangePhysics = useCallback((patch: Partial<PhysicsConfig>) => {
    setPhysicsConfig((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleResetPhysics = useCallback(() => {
    pushHistory(extras.resetPhysics);
    setPhysicsConfig({ ...DEFAULT_PHYSICS_CONFIG });
    physicsRef.current.reset();
    showToast(extras.toastPhysicsReset, { canUndo: true });
  }, [extras.resetPhysics, extras.toastPhysicsReset, physicsRef, pushHistory, showToast]);

  const handleChangeTrackingSource = useCallback(
    (src: TrackingSource) => {
      setTrackingSource(src);
      try {
        window.localStorage.setItem(TRACKING_SOURCE_STORAGE_KEY, src);
      } catch {
        // ignore storage errors
      }
      if (src === 'iphone') {
        if (trackerRef.current.isRunning() || cameraStartRef.current) {
          clearCamera();
        }
        if (!iphoneStatusRef.current.connected) {
          setTelemetry(IDLE_TELEMETRY);
        }
      }
    },
    [clearCamera, trackerRef]
  );

  const handleChangeMode = useCallback(
    (mode: TrackingMode) => {
      if (petOpenRef.current) {
        setTrackingMode(mode);
        if (mode === 'webcam' && !petStatusRef.current.webcamActive) {
          petSocketRef.current?.send({ type: 'tracking:command', action: 'start-webcam' });
        } else if (mode !== 'webcam' && petStatusRef.current.webcamActive) {
          petSocketRef.current?.send({ type: 'tracking:command', action: 'stop-webcam' });
        }
        return;
      }
      if (mode !== 'webcam' && (trackerRef.current.isRunning() || cameraStartRef.current)) {
        stopWebcam(mode);
        return;
      }
      setTrackingMode(mode);
      if (mode === 'webcam' && trackingSourceRef.current === 'webcam' && !trackerRef.current.isRunning()) {
        if (isMobileRef.current) {
          setMobileSheet('tracking');
        }
        void startWebcam();
      }
    },
    [startWebcam, stopWebcam, trackerRef]
  );

  const handleStartPrivacyTracking = useCallback(() => {
    setTrackingSource('webcam');
    setTrackingConfig((c) => ({ ...c, privacyMode: true }));
    handleChangeMode('webcam');
  }, [handleChangeMode]);

  const handleSelectExpression = useCallback(
    (id: string) => {
      const preset = EXPRESSION_PRESETS.find((e) => e.id === id);
      pushHistory(t.exprNames[id] ?? preset?.nameZh ?? id);
      setActiveExpressionId(id);
      setActiveVowelId(null);
      if (preset) {
        targetExprRef.current = { ...preset.params };
        if (petOpenRef.current) {
          for (const [k, v] of Object.entries(preset.params)) {
            if (typeof v === 'number') manualParamsRef.current[k as ParamId] = v;
          }
        }
      }
      pushSharedControl({ expressionId: id });
    },
    [manualParamsRef, pushHistory, pushSharedControl, t.exprNames]
  );

  const handleSelectVowel = useCallback((vowel: VowelPreset) => {
    setActiveVowelId(vowel.id);
    targetExprRef.current = { ...vowel.params };
    if (petOpenRef.current) {
      for (const [k, v] of Object.entries(vowel.params)) {
        if (typeof v === 'number') manualParamsRef.current[k as ParamId] = v;
      }
    }
  }, [manualParamsRef]);

  const handleChangeParam = useCallback((id: ParamId, value: number) => {
    targetExprRef.current = null;
    manualParamsRef.current[id] = value;
    setUiParams((prev) => ({ ...prev, [id]: value }));
    if (petOpenRef.current) {
      petSocketRef.current?.send({
        type: 'frame:params',
        frame: {
          source: 'manual',
          mouthOnly: false,
          params: { [id]: value },
          ts: Date.now(),
        },
      });
    }
    if (
      (trackingModeRef.current === 'cursor' || trackingModeRef.current === 'demo') &&
      (id.startsWith('ParamAngle') ||
        id.startsWith('ParamBody') ||
        id.startsWith('ParamEyeBall') ||
        id.startsWith('ParamArm'))
    ) {
      handleChangeMode('manual');
    }
  }, [handleChangeMode, manualParamsRef]);

  const handleResetParams = useCallback(() => {
    pushHistory(t.reset);
    const def = createDefaultParams();
    manualParamsRef.current = def;
    targetExprRef.current = null;
    physicsRef.current.reset();
    setActiveExpressionId('default');
    setActiveVowelId('REST');
    setUiParams(def);
    if (petOpenRef.current) {
      petSocketRef.current?.send({
        type: 'state:sync',
        state: buildPetSyncState({
          activeExpressionId: 'default',
          manualParams: def,
        }),
      });
    }
    showToast(t.toastParamsReset, { canUndo: true });
  }, [buildPetSyncState, manualParamsRef, physicsRef, pushHistory, showToast, t.reset, t.toastParamsReset]);

  const handleResetView = useCallback(() => {
    setRenderOptions((p) => ({
      ...p,
      zoom: isMobileRef.current ? 1.18 : 0.88,
      panX: 0,
      panY: isMobileRef.current ? -0.02 : -0.06,
    }));
  }, []);

  const handleToggleAudioLipSync = useCallback(async () => {
    if (petOpenRef.current) {
      const nextStop = petStatusRef.current.audioActive;
      petSocketRef.current?.send({
        type: 'tracking:command',
        action: nextStop ? 'stop-audio' : 'start-audio',
      });
      return;
    }
    if (audioActive) {
      audioRef.current.stop();
      setAudioActive(false);
      showToast(t.toastAudioOff);
    } else {
      try {
        await audioRef.current.start();
        setAudioActive(true);
        showToast(t.toastAudioOn);
      } catch {
        showToast(t.toastMicDenied);
      }
    }
  }, [audioActive, audioRef, showToast, t.toastAudioOff, t.toastAudioOn, t.toastMicDenied]);

  const handleCalibrate = useCallback(() => {
    if (petOpenRef.current) {
      petSocketRef.current?.send({ type: 'tracking:command', action: 'calibrate' });
      showToast(t.toastCalibrated);
      return;
    }
    trackerRef.current.calibrateNeutral();
    iphoneTrackerRef.current.calibrateNeutral();
    pushSharedControl({ calibrateSeq: Date.now() });
    showToast(t.toastCalibrated);
  }, [iphoneTrackerRef, pushSharedControl, showToast, t.toastCalibrated, trackerRef]);

  const handleTogglePet = useCallback(async () => {
    if (petBusy || !petStatusRef.current.available) return;
    setPetBusy(true);
    try {
      if (petStatusRef.current.open) {
        const res = await requestClosePet();
        if (res.status) setPetStatus(res.status);
        setTelemetry(IDLE_TELEMETRY);
        showToast(t.toastPetClosed);
      } else {
        const hadWebcam = trackerRef.current.isRunning() || Boolean(cameraStartRef.current);
        const hadAudio = audioActiveRef.current;
        if (hadWebcam) {
          clearCamera();
        }
        if (hadAudio) {
          audioRef.current.stop();
          setAudioActive(false);
        }
        const initialState = buildPetSyncState({
          webcamEnabled: hadWebcam,
          audioLipSyncEnabled: hadAudio,
        });
        const res = await requestOpenPet(initialState);
        if (res.ok && res.status) {
          setPetStatus(res.status);
          showToast(t.toastPetOpened);
        } else {
          if (hadWebcam) setTelemetry(IDLE_TELEMETRY);
          if (res.error?.includes('ELECTRON_NOT_INSTALLED')) {
            showToast(t.toastPetElectronMissing);
          } else {
            showToast(t.toastPetFailed);
          }
        }
      }
    } finally {
      setPetBusy(false);
    }
  }, [
    audioRef,
    buildPetSyncState,
    clearCamera,
    petBusy,
    showToast,
    t.toastPetClosed,
    t.toastPetElectronMissing,
    t.toastPetFailed,
    t.toastPetOpened,
    trackerRef,
  ]);

  const handlePetCommand = useCallback(async (action: PetCommandAction) => {
    const res = await requestPetCommand(action);
    if (res.status) {
      setPetStatus(res.status);
    }
  }, []);

  const handleToggleIphoneConnect = useCallback(async () => {
    if (iphoneStatusRef.current.connected) {
      setIphoneConnecting(true);
      try {
        const st = await iphoneTrackerRef.current.disconnectPhone();
        setIphoneStatus(st);
        setTelemetry(IDLE_TELEMETRY);
        showToast(t.toastIphoneDisconnected);
      } finally {
        setIphoneConnecting(false);
      }
      return;
    }

    const cleanIp = iphoneIpInput.trim();
    if (!cleanIp) {
      showToast(t.toastIphoneNeedIp);
      return;
    }
    try {
      window.localStorage.setItem(IPHONE_IP_STORAGE_KEY, cleanIp);
    } catch {
      // ignore storage errors
    }

    setIphoneConnecting(true);
    setTelemetry((prev) => ({ ...prev, error: undefined }));
    try {
      clearCamera();
      const portNum = Number(iphonePortInput.trim()) || 21412;
      const st = await iphoneTrackerRef.current.connectPhone(cleanIp, portNum);
      setIphoneBridgeAvailable(true);
      setIphoneStatus(st);
      setTrackingSource('iphone');
      setTrackingMode('webcam');
      const partVis: Record<string, boolean> = {};
      for (const [id, ps] of Object.entries(partStatesRef.current)) {
        partVis[id] = ps.visible;
      }
      pushSharedControl({
        characterId: targetCharacterId,
        expressionId: activeExpressionRef.current,
        partVisibility: partVis,
        trackingConfig: trackingConfigRef.current,
      });
      showToast(t.toastIphoneRequested);
    } catch (err) {
      const code = err instanceof Error ? err.message : '';
      const msg =
        code === 'INVALID_IPV4'
          ? t.toastIphoneInvalidIp
          : code === 'BRIDGE_UNAVAILABLE'
            ? t.iphoneBridgeLocalOnly
            : code && code !== 'CONNECT_FAILED'
              ? code
              : t.toastIphoneConnectFailed;
      if (code === 'BRIDGE_UNAVAILABLE') {
        setIphoneBridgeAvailable(false);
      }
      setTelemetry({ ...IDLE_TELEMETRY, error: msg });
      showToast(msg);
    } finally {
      setIphoneConnecting(false);
    }
  }, [
    clearCamera,
    iphoneIpInput,
    iphonePortInput,
    iphoneTrackerRef,
    pushSharedControl,
    showToast,
    t.iphoneBridgeLocalOnly,
    t.toastIphoneConnectFailed,
    t.toastIphoneDisconnected,
    t.toastIphoneInvalidIp,
    t.toastIphoneNeedIp,
    t.toastIphoneRequested,
    targetCharacterId,
  ]);

  const handleCopyObsUrl = useCallback(() => {
    const basePath = `${window.location.origin}${window.location.pathname}`;
    const obsUrl = `${basePath}?obs=1&char=${encodeURIComponent(targetCharacterId)}&zoom=1.25&panY=-0.18`;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      void navigator.clipboard.writeText(obsUrl).then(
        () => showToast(t.toastObsUrlCopied),
        () => showToast(obsUrl)
      );
    } else {
      showToast(obsUrl);
    }
  }, [showToast, t.toastObsUrlCopied, targetCharacterId]);

  // Probe & subscribe to the local Vite iPhone UDP -> SSE bridge (gracefully skipped on static hosts)
  const shouldProbeBridge = isObsMode || trackingSource === 'iphone' || isLocalBridgeHost();
  useEffect(() => {
    if (!shouldProbeBridge) return;
    let cancelled = false;
    const tracker = iphoneTrackerRef.current;

    async function initBridge() {
      const probed = await tracker.probeBridge();
      if (cancelled) return;
      if (!probed) {
        setIphoneBridgeAvailable(false);
        return;
      }
      setIphoneBridgeAvailable(true);
      setIphoneStatus(probed);
      if (probed.iphoneIp) {
        setIphoneIpInput((cur) => cur || probed.iphoneIp);
      }

      tracker.subscribe({
        onStatus: (st) => {
          setIphoneStatus(st);
          if (st.iphoneIp) {
            setIphoneIpInput((cur) => cur || st.iphoneIp);
          }
          if (
            !isObsMode &&
            st.receiving &&
            trackingSourceRef.current === 'iphone' &&
            trackingModeRef.current !== 'webcam'
          ) {
            setTrackingMode('webcam');
          }
          if (
            !st.connected &&
            trackingSourceRef.current === 'iphone' &&
            !trackerRef.current.isRunning()
          ) {
            setTelemetry((prev) => (prev.error ? prev : IDLE_TELEMETRY));
          }
        },
        onControl: (ctrl) => {
          syncedControlRef.current = ctrl;
          if (!isObsMode) return;
          const syncedPack = findCharacterPack(ctrl.characterId);
          if (syncedPack) {
            setTargetCharacterId(syncedPack.id);
          }
          if (ctrl.expressionId) {
            setActiveExpressionId(ctrl.expressionId);
            setActiveVowelId(null);
            const preset = EXPRESSION_PRESETS.find((e) => e.id === ctrl.expressionId);
            if (preset) {
              targetExprRef.current = { ...preset.params };
            }
          }
          if (ctrl.partVisibility && typeof ctrl.partVisibility === 'object') {
            const visPatch = ctrl.partVisibility;
            setPartStates((prev) => {
              const next = { ...prev };
              for (const [partId, visible] of Object.entries(visPatch)) {
                next[partId] = { ...(next[partId] ?? { visible: true, opacity: 1 }), visible };
              }
              return next;
            });
          }
          if (ctrl.trackingConfig) {
            setTrackingConfig((c) => ({ ...c, ...ctrl.trackingConfig }));
          }
          if (ctrl.calibrateSeq && ctrl.calibrateSeq > lastAppliedCalibrateSeqRef.current) {
            lastAppliedCalibrateSeqRef.current = ctrl.calibrateSeq;
            tracker.calibrateNeutral();
          }
        },
        onHotkey: (hk) => {
          if (hk >= 1 && hk <= EXPRESSION_PRESETS.length) {
            const preset = EXPRESSION_PRESETS[hk - 1];
            if (preset) {
              setActiveExpressionId(preset.id);
              setActiveVowelId(null);
              targetExprRef.current = { ...preset.params };
              if (!isObsMode) {
                pushSharedControl({ expressionId: preset.id });
              }
            }
          }
        },
      });
    }

    void initBridge();
    return () => {
      cancelled = true;
      tracker.unsubscribe();
    };
  }, [iphoneTrackerRef, isObsMode, pushSharedControl, shouldProbeBridge, trackerRef]);

  const handleSnapshot = useCallback(() => {
    const dataUrl = rendererRef.current?.captureSnapshot();
    if (!dataUrl) return;
    const a = document.createElement('a');
    a.href = dataUrl;
    a.download = `${activePack.id}-live2d-${Date.now()}.png`;
    a.click();
    showToast(t.toastSnapshotSaved);
  }, [activePack.id, showToast, t.toastSnapshotSaved]);

  const handleExportRigJson = useCallback(() => {
    if (!manifest) return;
    const payload = {
      ...manifest,
      currentParams: liveParamsRef.current,
      physicsConfig,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${activePack.id}-live2d-rig.json`;
    a.click();
    URL.revokeObjectURL(url);
    showToast(t.toastExported);
  }, [activePack.id, liveParamsRef, manifest, physicsConfig, showToast, t.toastExported]);

  const handleToggleInspector = useCallback(() => {
    setInspectorOpen((v) => !v);
  }, []);

  const handleOpenCommandPalette = useCallback(() => setCommandPaletteOpen(true), []);
  const handleCloseCommandPalette = useCallback(() => setCommandPaletteOpen(false), []);
  const handleOpenShortcuts = useCallback(() => setShortcutsOpen(true), []);
  const handleCloseShortcuts = useCallback(() => setShortcutsOpen(false), []);

  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.07 : 0.93;
      setRenderOptions((prev) => ({
        ...prev,
        zoom: Math.max(0.55, Math.min(2.6, prev.zoom * factor)),
      }));
    };
    stage.addEventListener('wheel', onWheel, { passive: false });
    return () => stage.removeEventListener('wheel', onWheel);
  }, []);

  // Desktop drag pan (guarded strictly to canvas clicks so HUD buttons inside <main> never start drags)
  const handleStageMouseDown = (e: React.MouseEvent) => {
    if (e.button !== 0 || e.target !== canvasRef.current) return;
    isDraggingRef.current = true;
    dragStartRef.current = {
      x: e.clientX,
      y: e.clientY,
      panX: renderOptions.panX,
      panY: renderOptions.panY,
    };
  };

  const handleStageMouseMove = (e: React.MouseEvent) => {
    if (!isDraggingRef.current) return;
    const dx = ((e.clientX - dragStartRef.current.x) / window.innerWidth) * 2;
    const dy = -((e.clientY - dragStartRef.current.y) / window.innerHeight) * 2;
    setRenderOptions((prev) => ({
      ...prev,
      panX: Math.max(-0.8, Math.min(0.8, dragStartRef.current.panX + dx)),
      panY: Math.max(-0.8, Math.min(0.8, dragStartRef.current.panY + dy)),
    }));
  };

  const handleStageMouseUp = () => {
    isDraggingRef.current = false;
  };

  const handleStageDoubleClick = (e: React.MouseEvent) => {
    if (e.target !== canvasRef.current) return;
    handleResetView();
  };

  // Mobile native multi-touch gestures: 1-finger follow/pan, 2-finger pinch-zoom & pan, double-tap reset
  const handleStageTouchStart = (e: React.TouchEvent) => {
    if (e.target !== canvasRef.current) return;
    const g = touchGestureRef.current;
    if (e.touches.length === 1) {
      const touch = e.touches[0];
      const now = Date.now();
      if (now - g.lastTapTime < 280) {
        handleResetView();
        g.lastTapTime = 0;
        g.mode = 'none';
        return;
      }
      g.lastTapTime = now;
      g.mode = 'single';
      g.startX = touch.clientX;
      g.startY = touch.clientY;
      g.startPanX = renderOptionsRef.current.panX;
      g.startPanY = renderOptionsRef.current.panY;

      if (trackingModeRef.current === 'cursor') {
        const nx = (touch.clientX / window.innerWidth) * 2 - 1;
        const ny = -((touch.clientY / window.innerHeight) * 2 - 1);
        cursorTargetRef.current = {
          x: Math.max(-1, Math.min(1, nx)),
          y: Math.max(-1, Math.min(1, ny)),
        };
      }
    } else if (e.touches.length === 2) {
      const [t0, t1] = [e.touches[0], e.touches[1]];
      const dist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
      g.mode = 'pinch';
      g.startDist = Math.max(10, dist);
      g.startZoom = renderOptionsRef.current.zoom;
      g.startX = (t0.clientX + t1.clientX) * 0.5;
      g.startY = (t0.clientY + t1.clientY) * 0.5;
      g.startPanX = renderOptionsRef.current.panX;
      g.startPanY = renderOptionsRef.current.panY;
    }
  };

  const handleStageTouchMove = (e: React.TouchEvent) => {
    const g = touchGestureRef.current;
    if (g.mode === 'single' && e.touches.length === 1) {
      const touch = e.touches[0];
      if (trackingModeRef.current === 'cursor') {
        const nx = (touch.clientX / window.innerWidth) * 2 - 1;
        const ny = -((touch.clientY / window.innerHeight) * 2 - 1);
        cursorTargetRef.current = {
          x: Math.max(-1, Math.min(1, nx)),
          y: Math.max(-1, Math.min(1, ny)),
        };
      } else {
        const dx = ((touch.clientX - g.startX) / window.innerWidth) * 2;
        const dy = -((touch.clientY - g.startY) / window.innerHeight) * 2;
        setRenderOptions((prev) => ({
          ...prev,
          panX: Math.max(-0.85, Math.min(0.85, g.startPanX + dx)),
          panY: Math.max(-0.85, Math.min(0.85, g.startPanY + dy)),
        }));
      }
    } else if (g.mode === 'pinch' && e.touches.length === 2) {
      const [t0, t1] = [e.touches[0], e.touches[1]];
      const dist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
      const midX = (t0.clientX + t1.clientX) * 0.5;
      const midY = (t0.clientY + t1.clientY) * 0.5;
      const nextZoom = Math.max(0.55, Math.min(2.6, g.startZoom * (dist / g.startDist)));
      const dx = ((midX - g.startX) / window.innerWidth) * 2;
      const dy = -((midY - g.startY) / window.innerHeight) * 2;
      setRenderOptions((prev) => ({
        ...prev,
        zoom: nextZoom,
        panX: Math.max(-0.85, Math.min(0.85, g.startPanX + dx)),
        panY: Math.max(-0.85, Math.min(0.85, g.startPanY + dy)),
      }));
    }
  };

  const handleStageTouchEnd = (e: React.TouchEvent) => {
    if (e.touches.length === 0) {
      touchGestureRef.current.mode = 'none';
    }
  };

  const stageBgClass = isObsMode
    ? ''
    : renderOptions.backgroundStyle === 'transparent'
      ? 'checker-backdrop'
      : renderOptions.backgroundStyle === 'studio'
        ? 'studio-stage-grid'
        : '';

  const stageBgStyle: React.CSSProperties = isObsMode
    ? { background: 'transparent' }
    : renderOptions.backgroundStyle === 'dark'
      ? { background: 'radial-gradient(circle at 50% 40%, #17223a 0%, #090d16 100%)' }
      : renderOptions.backgroundStyle === 'chroma'
        ? { background: '#00b140' }
        : {};

  // Auto-start webcam face tracking in OBS mode only when explicitly requested via ?obs=1&mode=webcam&source=webcam
  useEffect(() => {
    if (
      isObsMode &&
      initialQueryRef.current.mode === 'webcam' &&
      initialQueryRef.current.source === 'webcam'
    ) {
      void startWebcam();
    }
  }, [initialQueryRef, isObsMode, startWebcam]);

  // Global keyboard-first studio shortcuts
  useEffect(() => {
    if (isObsMode) return;
    const onKey = (e: KeyboardEvent) => {
      const mod = e.metaKey || e.ctrlKey;
      if (mod && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setShortcutsOpen(false);
        setCommandPaletteOpen((v) => !v);
        return;
      }
      if (mod && e.key.toLowerCase() === 'z') {
        if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
        e.preventDefault();
        if (e.shiftKey) {
          handleRedo();
        } else {
          handleUndo();
        }
        return;
      }
      if (e.key === 'Escape') {
        if (commandPaletteOpen) {
          setCommandPaletteOpen(false);
          return;
        }
        if (shortcutsOpen) {
          setShortcutsOpen(false);
          return;
        }
        return;
      }
      if (commandPaletteOpen || shortcutsOpen) return;
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        e.target instanceof HTMLSelectElement
      ) {
        return;
      }
      if (mod || e.altKey) return;

      const lower = e.key.toLowerCase();
      if (e.key === '?') {
        e.preventDefault();
        setShortcutsOpen(true);
      } else if (lower === 'm' && CHARACTER_PACKS.length > 1) {
        e.preventDefault();
        handleSelectCharacter(getNextCharacterId(targetCharacterId));
      } else if (lower === 'w') {
        e.preventDefault();
        setRenderOptions((p) => ({ ...p, showMeshWireframe: !p.showMeshWireframe }));
      } else if (lower === 'd') {
        e.preventDefault();
        handleToggleTheme();
      } else if (e.key === '0') {
        e.preventDefault();
        handleResetView();
      } else if (e.key === ' ') {
        e.preventDefault();
        handleChangeMode(trackingModeRef.current === 'demo' ? 'cursor' : 'demo');
      } else {
        const idx = parseInt(e.key, 10);
        if (idx >= 1 && idx <= EXPRESSION_PRESETS.length) {
          handleSelectExpression(EXPRESSION_PRESETS[idx - 1].id);
        }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [
    commandPaletteOpen,
    handleChangeMode,
    handleRedo,
    handleResetView,
    handleSelectCharacter,
    handleSelectExpression,
    handleToggleTheme,
    handleUndo,
    isObsMode,
    shortcutsOpen,
    targetCharacterId,
  ]);

  return (
    <div className="relative w-screen h-[100dvh] overflow-hidden select-none">
      {/* Hidden video element for headless OBS webcam mode */}
      {isObsMode && (
        <video
          ref={videoRef}
          playsInline
          autoPlay
          muted
          className="fixed w-px h-px opacity-0 pointer-events-none"
        />
      )}

      {/* Desktop Chrome (>= 1024px) */}
      {!isObsMode && !isMobile && (
        <>
          <TopToolbar
            activeCharacterId={targetCharacterId}
            onSelectCharacter={handleSelectCharacter}
            characterLoading={isSwitchingCharacter}
            trackingMode={trackingMode}
            onChangeMode={handleChangeMode}
            showMeshWireframe={renderOptions.showMeshWireframe}
            backgroundStyle={renderOptions.backgroundStyle}
            onChangeRenderOptions={handleChangeRenderOptions}
            theme={theme}
            onToggleTheme={handleToggleTheme}
            onSnapshot={handleSnapshot}
            faceDetected={telemetry.faceDetected}
            onOpenCommandPalette={handleOpenCommandPalette}
            onOpenShortcuts={handleOpenShortcuts}
            petBridgeAvailable={petStatus.available}
            petOpen={petStatus.open}
            petBusy={petBusy}
            onTogglePet={() => void handleTogglePet()}
          />

          <TrackingDock
            activeExpressionId={activeExpressionId}
            onSelectExpression={handleSelectExpression}
            activeVowelId={activeVowelId}
            onSelectVowel={handleSelectVowel}
            characterProps={activePack.props}
            partStates={partStates}
            onToggleProp={handleToggleProp}
            onToggleAllProps={handleToggleAllProps}
            trackingConfig={trackingConfig}
            onChangeTrackingConfig={handleChangeTrackingConfig}
            telemetry={telemetry}
            cameraStarting={cameraStarting}
            onToggleCamera={handleToggleCamera}
            onCalibrate={handleCalibrate}
            onToggleAudioLipSync={() => void handleToggleAudioLipSync()}
            audioActive={petStatus.open ? petStatus.audioActive : audioActive}
            videoRef={videoRef}
            overlayCanvasRef={overlayCanvasRef}
            trackingSource={trackingSource}
            onChangeTrackingSource={handleChangeTrackingSource}
            iphoneBridgeAvailable={iphoneBridgeAvailable}
            iphoneStatus={iphoneStatus}
            iphoneIpInput={iphoneIpInput}
            onChangeIphoneIpInput={setIphoneIpInput}
            iphonePortInput={iphonePortInput}
            onChangeIphonePortInput={setIphonePortInput}
            iphoneConnecting={iphoneConnecting}
            onToggleIphoneConnect={() => void handleToggleIphoneConnect()}
            onCopyObsUrl={handleCopyObsUrl}
          />

          <InspectorPanel
            open={inspectorOpen}
            onToggleOpen={handleToggleInspector}
            tab={inspectorTab}
            onChangeTab={setInspectorTab}
            capabilities={capabilities}
            params={uiParams}
            onChangeParam={handleChangeParam}
            onResetParams={handleResetParams}
            manifest={manifest}
            partStates={partStates}
            onChangePartState={handleChangePartState}
            onTogglePartGroup={handleTogglePartGroup}
            onResetParts={handleResetParts}
            physicsConfig={physicsConfig}
            onChangePhysics={handleChangePhysics}
            onResetPhysics={handleResetPhysics}
            onExportRigJson={handleExportRigJson}
          />
        </>
      )}

      {/* Mobile & Compact Tablet Chrome (< 1024px) */}
      {!isObsMode && isMobile && (
        <MobileStudioChrome
          activeCharacterId={targetCharacterId}
          onSelectCharacter={handleSelectCharacter}
          characterLoading={isSwitchingCharacter}
          capabilities={capabilities}
          characterProps={activePack.props}
          onToggleProp={handleToggleProp}
          onToggleAllProps={handleToggleAllProps}
          activeSheet={mobileSheet}
          onChangeSheet={setMobileSheet}
          trackingMode={trackingMode}
          onChangeMode={handleChangeMode}
          renderOptions={renderOptions}
          onChangeRenderOptions={handleChangeRenderOptions}
          onResetView={handleResetView}
          theme={theme}
          onToggleTheme={handleToggleTheme}
          onSnapshot={handleSnapshot}
          fpsSpanRef={mobileFpsSpanRef}
          activeExpressionId={activeExpressionId}
          onSelectExpression={handleSelectExpression}
          activeVowelId={activeVowelId}
          onSelectVowel={handleSelectVowel}
          trackingConfig={trackingConfig}
          onChangeTrackingConfig={handleChangeTrackingConfig}
          telemetry={telemetry}
          cameraStarting={cameraStarting}
          onToggleCamera={handleToggleCamera}
          onCalibrate={handleCalibrate}
          onToggleAudioLipSync={() => void handleToggleAudioLipSync()}
          audioActive={petStatus.open ? petStatus.audioActive : audioActive}
          videoRef={videoRef}
          overlayCanvasRef={overlayCanvasRef}
          params={uiParams}
          onChangeParam={handleChangeParam}
          onResetParams={handleResetParams}
          manifest={manifest}
          partStates={partStates}
          onChangePartState={handleChangePartState}
          physicsConfig={physicsConfig}
          onChangePhysics={handleChangePhysics}
          onExportRigJson={handleExportRigJson}
        />
      )}

      {/* Full-Bleed Live2D WebGL2 Stage (Mouse + Multi-Touch Pinch/Pan/Follow) */}
      <main
        ref={stageRef}
        className={`relative w-full h-full flex items-center justify-center touch-none cursor-grab active:cursor-grabbing ${stageBgClass}`}
        style={stageBgStyle}
        onMouseDown={handleStageMouseDown}
        onMouseMove={handleStageMouseMove}
        onMouseUp={handleStageMouseUp}
        onMouseLeave={handleStageMouseUp}
        onDoubleClick={handleStageDoubleClick}
        onTouchStart={handleStageTouchStart}
        onTouchMove={handleStageTouchMove}
        onTouchEnd={handleStageTouchEnd}
        onTouchCancel={handleStageTouchEnd}
      >
        <canvas
          ref={canvasRef}
          className={`w-full h-full block relative z-10 stage-canvas-transition ${
            petStatus.open ? 'opacity-0 pointer-events-none' : ''
          }`}
          style={{
            opacity: petStatus.open ? 0 : isSwitchingCharacter ? 0.65 : 1,
            transform: isSwitchingCharacter ? 'scale(0.985)' : 'scale(1)',
          }}
        />

        {petStatus.open && !isObsMode && (
          <div
            onMouseDown={(e) => e.stopPropagation()}
            className="absolute z-20 w-[360px] max-w-[90vw] rounded-[24px] hig-material-elevated p-6 flex flex-col items-center text-center gap-4"
          >
            <div
              className="w-12 h-12 rounded-2xl flex items-center justify-center"
              style={{
                background: 'var(--md-sys-color-primary-container)',
                color: 'var(--md-sys-color-on-primary-container)',
              }}
            >
              <PictureInPicture2 className="w-6 h-6" />
            </div>

            <div className="flex flex-col gap-1.5">
              <h2 className="text-[16px] font-semibold text-[var(--md-sys-color-on-surface)]">
                {t.petStageTitle}
              </h2>
              <p className="text-[12.5px] leading-relaxed text-[var(--md-sys-color-on-surface-variant)]">
                {t.petStageDesc}
              </p>
            </div>

            <div className="flex flex-wrap items-center justify-center gap-1.5">
              <span
                className="px-2.5 py-0.5 rounded-full text-[11px] font-medium"
                style={{
                  background: 'var(--md-sys-color-secondary-container)',
                  color: 'var(--md-sys-color-on-secondary-container)',
                }}
              >
                {activeCopy.name}
              </span>
              {petStatus.webcamActive && (
                <span
                  className="px-2.5 py-0.5 rounded-full text-[11px] font-medium"
                  style={{
                    background: 'var(--md-sys-color-tertiary-container)',
                    color: 'var(--md-sys-color-on-tertiary-container)',
                  }}
                >
                  {t.petTrackingActive}
                </span>
              )}
              {petStatus.clickThroughLocked && (
                <span
                  className="px-2.5 py-0.5 rounded-full text-[11px] font-medium"
                  style={{
                    background: 'var(--md-sys-color-surface-container-highest)',
                    color: 'var(--md-sys-color-on-surface)',
                  }}
                >
                  {t.petLockedBadge}
                </span>
              )}
              {!petStatus.visible && (
                <span
                  className="px-2.5 py-0.5 rounded-full text-[11px] font-medium"
                  style={{
                    background: 'var(--md-sys-color-error-container)',
                    color: 'var(--md-sys-color-on-error-container)',
                  }}
                >
                  {t.petHiddenBadge}
                </span>
              )}
            </div>

            <div className="w-full flex flex-col gap-2 pt-1">
              <button
                type="button"
                disabled={petBusy}
                onClick={() => void handleTogglePet()}
                className="md3-interactive w-full h-9 rounded-full text-[13px] font-medium cursor-pointer disabled:opacity-60"
                style={{
                  background: 'var(--md-sys-color-primary)',
                  color: 'var(--md-sys-color-on-primary)',
                }}
              >
                {t.petRecall}
              </button>

              <div className="grid grid-cols-3 gap-1.5">
                <button
                  type="button"
                  onClick={() => void handlePetCommand('toggle-visible')}
                  className="md3-interactive h-8 px-2 rounded-full text-[11.5px] font-medium flex items-center justify-center gap-1 cursor-pointer"
                  style={{
                    background: 'var(--md-sys-color-surface-container)',
                    color: 'var(--md-sys-color-on-surface)',
                    border: '1px solid var(--md-sys-color-outline-variant)',
                  }}
                >
                  {petStatus.visible ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                  <span className="truncate">{petStatus.visible ? t.petHide : t.petShow}</span>
                </button>

                <button
                  type="button"
                  onClick={() => void handlePetCommand('toggle-lock')}
                  className="md3-interactive h-8 px-2 rounded-full text-[11.5px] font-medium flex items-center justify-center gap-1 cursor-pointer"
                  style={{
                    background: petStatus.clickThroughLocked
                      ? 'var(--md-sys-color-secondary-container)'
                      : 'var(--md-sys-color-surface-container)',
                    color: petStatus.clickThroughLocked
                      ? 'var(--md-sys-color-on-secondary-container)'
                      : 'var(--md-sys-color-on-surface)',
                    border: '1px solid var(--md-sys-color-outline-variant)',
                  }}
                >
                  {petStatus.clickThroughLocked ? (
                    <Unlock className="w-3.5 h-3.5" />
                  ) : (
                    <Lock className="w-3.5 h-3.5" />
                  )}
                  <span className="truncate">
                    {petStatus.clickThroughLocked ? t.petUnlock : t.petLock}
                  </span>
                </button>

                <button
                  type="button"
                  onClick={() => void handlePetCommand('reset-bounds')}
                  className="md3-interactive h-8 px-2 rounded-full text-[11.5px] font-medium flex items-center justify-center gap-1 cursor-pointer"
                  style={{
                    background: 'var(--md-sys-color-surface-container)',
                    color: 'var(--md-sys-color-on-surface)',
                    border: '1px solid var(--md-sys-color-outline-variant)',
                  }}
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span className="truncate">{t.reset}</span>
                </button>
              </div>
            </div>
          </div>
        )}

        {isInitialLoading && (
          <div className="absolute inset-0 z-20 flex flex-col items-center justify-center gap-3 pointer-events-none">
            <div className="w-10 h-10 rounded-full border-[3px] border-[var(--md-sys-color-primary)] border-t-transparent animate-spin" />
            <p className="text-[13px] font-medium text-[var(--md-sys-color-on-surface-variant)]">
              {t.loadingModel}
            </p>
          </div>
        )}

        {loadError && (
          <div
            className="absolute z-20 px-4 py-3 rounded-[16px] text-[13px] font-medium"
            style={{
              background: 'var(--md-sys-color-error-container)',
              color: 'var(--md-sys-color-on-error-container)',
            }}
          >
            {t.loadFailed}: {loadError}
          </div>
        )}

        {!isObsMode && !isMobile && <WorkshopShelf placement="desktop" />}

        {/* Desktop Floating Bottom Stage HUD Pill */}
        {!isObsMode && !isMobile && (
          <div className="fixed bottom-4 left-1/2 -translate-x-1/2 z-20 h-10 px-2 rounded-full hig-material flex items-center gap-1">
            <button
              type="button"
              onClick={handleUndo}
              disabled={!historyMeta.canUndo}
              className="md3-interactive w-7 h-7 rounded-full flex items-center justify-center cursor-pointer disabled:opacity-35 disabled:cursor-default hover:bg-black/5 dark:hover:bg-white/10"
              title={`${t.undo} (⌘Z)`}
              aria-label={t.undo}
            >
              <Undo2 className="w-3.5 h-3.5" />
            </button>

            <button
              type="button"
              onClick={handleRedo}
              disabled={!historyMeta.canRedo}
              className="md3-interactive w-7 h-7 rounded-full flex items-center justify-center cursor-pointer disabled:opacity-35 disabled:cursor-default hover:bg-black/5 dark:hover:bg-white/10"
              title={`${t.redo} (⌘⇧Z)`}
              aria-label={t.redo}
            >
              <Redo2 className="w-3.5 h-3.5" />
            </button>

            <div className="w-px h-4 mx-0.5" style={{ background: 'var(--hig-separator)' }} />

            <button
              type="button"
              onClick={() =>
                setRenderOptions((p) => ({ ...p, zoom: Math.max(0.55, p.zoom - 0.12) }))
              }
              className="md3-interactive w-7 h-7 rounded-full flex items-center justify-center cursor-pointer hover:bg-black/5 dark:hover:bg-white/10"
              title={t.zoomOut}
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>

            <span className="font-mono-num text-[11px] font-semibold w-11 text-center">
              {Math.round(renderOptions.zoom * 100)}%
            </span>

            <button
              type="button"
              onClick={() =>
                setRenderOptions((p) => ({ ...p, zoom: Math.min(2.6, p.zoom + 0.12) }))
              }
              className="md3-interactive w-7 h-7 rounded-full flex items-center justify-center cursor-pointer hover:bg-black/5 dark:hover:bg-white/10"
              title={t.zoomIn}
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>

            <div className="w-px h-4 mx-0.5" style={{ background: 'var(--hig-separator)' }} />

            <button
              type="button"
              onClick={handleResetView}
              className="md3-interactive px-2 h-7 rounded-full text-[11px] font-medium flex items-center gap-1 cursor-pointer hover:bg-black/5 dark:hover:bg-white/10"
              title={`${t.recenter} (0)`}
            >
              <Maximize2 className="w-3 h-3" />
              <span>{t.recenter}</span>
            </button>

            <div className="w-px h-4 mx-0.5" style={{ background: 'var(--hig-separator)' }} />

            <div className="flex items-center gap-1.5 px-2 text-[11px] font-mono-num text-[var(--md-sys-color-on-surface-variant)]">
              <span className="w-2 h-2 rounded-full" style={{ background: '#49C936' }} />
              <span>
                <span ref={desktopFpsSpanRef}>60</span> FPS
              </span>
            </div>
          </div>
        )}
      </main>

      {/* Command Palette (⌘K / Ctrl+K) */}
      {!isObsMode && (
        <CommandPalette
          open={commandPaletteOpen}
          onClose={handleCloseCommandPalette}
          activeCharacterId={targetCharacterId}
          onSelectCharacter={handleSelectCharacter}
          activeExpressionId={activeExpressionId}
          onSelectExpression={handleSelectExpression}
          characterProps={activePack.props}
          partStates={partStates}
          onToggleProp={handleToggleProp}
          onToggleAllProps={handleToggleAllProps}
          trackingMode={trackingMode}
          onChangeMode={handleChangeMode}
          onStartPrivacyTracking={handleStartPrivacyTracking}
          onToggleAudioLipSync={() => void handleToggleAudioLipSync()}
          audioActive={petStatus.open ? petStatus.audioActive : audioActive}
          showMeshWireframe={renderOptions.showMeshWireframe}
          backgroundStyle={renderOptions.backgroundStyle}
          onChangeRenderOptions={handleChangeRenderOptions}
          theme={theme}
          onToggleTheme={handleToggleTheme}
          onSnapshot={handleSnapshot}
          onResetParams={handleResetParams}
          onResetView={handleResetView}
          onResetParts={handleResetParts}
          onResetPhysics={handleResetPhysics}
          onToggleInspector={handleToggleInspector}
          inspectorOpen={inspectorOpen}
          onExportRigJson={handleExportRigJson}
          onUndo={handleUndo}
          onRedo={handleRedo}
          canUndo={historyMeta.canUndo}
          canRedo={historyMeta.canRedo}
          onOpenShortcuts={handleOpenShortcuts}
        />
      )}

      {/* Keyboard Shortcuts Reference Modal (?) */}
      {!isObsMode && <ShortcutHelpModal open={shortcutsOpen} onClose={handleCloseShortcuts} />}

      {/* Adaptive Toast Notification with optional Undo button */}
      {toast && (
        <div
          className="fixed left-1/2 -translate-x-1/2 z-40 px-4 py-2 rounded-full hig-material-elevated flex items-center gap-2 text-[12px] font-medium whitespace-nowrap"
          style={{
            color: 'var(--md-sys-color-on-surface)',
            ...(isMobile
              ? { top: 'calc(max(8px, env(safe-area-inset-top)) + 58px)' }
              : { bottom: '64px' }),
          }}
        >
          <Sparkles className="w-3.5 h-3.5 text-[var(--md-sys-color-primary)]" />
          <span>{toast.message}</span>
          {toast.canUndo && (
            <button
              type="button"
              onClick={handleUndo}
              className="md3-interactive ml-1 px-2 py-0.5 rounded-full text-[11px] font-semibold cursor-pointer"
              style={{
                background: 'var(--md-sys-color-primary-container)',
                color: 'var(--md-sys-color-on-primary-container)',
              }}
            >
              {t.undo}
            </button>
          )}
        </div>
      )}
    </div>
  );
}

export default App;
