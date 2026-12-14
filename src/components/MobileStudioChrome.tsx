import React, { useEffect, useRef, useState } from 'react';
import {
  Camera,
  Crosshair,
  Download,
  Eye,
  EyeOff,
  FlipHorizontal2,
  Grid3X3,
  Hand,
  Layers,
  Maximize2,
  Mic,
  MicOff,
  Moon,
  RotateCcw,
  Shield,
  Sliders,
  SlidersHorizontal,
  Smile,
  Sparkles,
  Sun,
  Video,
  VideoOff,
  Volume2,
  Wind,
  X,
  AlertCircle,
  CheckCircle2,
  ZoomIn,
} from 'lucide-react';
import {
  EXPRESSION_PRESETS,
  VOWEL_PRESETS,
  type CharacterId,
  type FaceTrackingConfig,
  type Live2DPartMeta,
  type ParamGroupId,
  type ParamId,
  type ParamValues,
  type PhysicsConfig,
  type RenderOptions,
  type RigCapabilities,
  type RigManifest,
  type TrackingMode,
  type TrackingTelemetry,
  type VowelPreset,
} from '../types/live2d';
import type { CharacterPropSpec } from '../characters/types';
import { resolvePropLabel } from '../characters/registry';
import { CharacterSwitcher } from './CharacterSwitcher';
import { useStudioExtras } from './studioI18nExtras';
import { filterParamDefinitionsForCapabilities } from './studioPanelModel';
import { StudioSlider } from './StudioSlider';
import { SpeechPanel, useSpeechDict } from './SpeechPanel';
import { useI18n } from '../i18n/translations';
import { LanguageSwitcher } from './LanguageSwitcher';
import {
  BrandLinkWithGuide,
  BilibiliLogoIcon,
  BILIBILI_URL,
  GitHubLogoIcon,
  GITHUB_REPO_URL,
  XLogoIcon,
  X_POST_URL,
} from './BrandLinkWithGuide';
import { PartPreviewModal } from './PartPreviewModal';
import { WorkshopShelf } from './WorkshopShelf';

export type MobileSheetId =
  | 'expr'
  | 'tracking'
  | 'speech'
  | 'params'
  | 'parts'
  | 'physics'
  | null;
type PartFilter = 'all' | 'face' | 'hair' | 'body' | 'accessory';

interface MobileStudioChromeProps {
  activeCharacterId: CharacterId;
  onSelectCharacter: (id: CharacterId) => void;
  characterLoading?: boolean;
  capabilities: RigCapabilities;
  characterProps: readonly CharacterPropSpec[];
  onToggleProp: (propId: string) => void;
  onToggleAllProps: (visible: boolean) => void;
  activeSheet: MobileSheetId;
  onChangeSheet: (sheet: MobileSheetId) => void;
  trackingMode: TrackingMode;
  onChangeMode: (mode: TrackingMode) => void;
  renderOptions: RenderOptions;
  onChangeRenderOptions: (patch: Partial<RenderOptions>) => void;
  onResetView: () => void;
  theme: 'light' | 'dark';
  onToggleTheme: () => void;
  onSnapshot: () => void;
  fpsSpanRef: React.RefObject<HTMLSpanElement | null>;
  // Expressions & vowels
  activeExpressionId: string;
  onSelectExpression: (id: string) => void;
  activeVowelId: VowelPreset['id'] | null;
  onSelectVowel: (vowel: VowelPreset) => void;
  // Face tracking
  trackingConfig: FaceTrackingConfig;
  onChangeTrackingConfig: (patch: Partial<FaceTrackingConfig>) => void;
  telemetry: TrackingTelemetry;
  cameraStarting: boolean;
  onToggleCamera: () => void;
  onCalibrate: () => void;
  onToggleAudioLipSync: () => void;
  audioActive: boolean;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  overlayCanvasRef: React.RefObject<HTMLCanvasElement | null>;
  // Inspector (params / parts / physics)
  params: ParamValues;
  onChangeParam: (id: ParamId, value: number) => void;
  onResetParams: () => void;
  manifest: RigManifest | null;
  partStates: Record<string, { visible: boolean; opacity: number }>;
  onChangePartState: (id: string, patch: { visible?: boolean; opacity?: number }) => void;
  physicsConfig: PhysicsConfig;
  onChangePhysics: (patch: Partial<PhysicsConfig>) => void;
  onExportRigJson: () => void;
}

const MODE_ITEMS: Array<{ id: TrackingMode; label: string; icon: React.ReactNode }> = [
  { id: 'cursor', label: '跟随', icon: <Hand className="w-3.5 h-3.5" /> },
  { id: 'demo', label: '演示', icon: <Sparkles className="w-3.5 h-3.5" /> },
  { id: 'webcam', label: '面捕', icon: <Video className="w-3.5 h-3.5" /> },
  { id: 'manual', label: '手动', icon: <SlidersHorizontal className="w-3.5 h-3.5" /> },
];

const BG_CYCLE: Array<{ id: RenderOptions['backgroundStyle']; label: string }> = [
  { id: 'studio', label: '网格' },
  { id: 'dark', label: '暗夜' },
  { id: 'transparent', label: '透明' },
  { id: 'chroma', label: '绿幕' },
];

const PARAM_GROUPS: Array<{ id: ParamGroupId; title: string }> = [
  { id: 'head', title: '头部' },
  { id: 'eyes', title: '眼部' },
  { id: 'mouth', title: '口部' },
  { id: 'brows', title: '眉毛' },
  { id: 'body', title: '身体' },
  { id: 'physics', title: '物理' },
];

const PART_FILTERS: Array<{ id: PartFilter; label: string }> = [
  { id: 'all', label: '全部' },
  { id: 'face', label: '面部' },
  { id: 'hair', label: '头发' },
  { id: 'body', label: '身体' },
  { id: 'accessory', label: '配饰' },
];

const DOCK_TABS: Array<{ id: Exclude<MobileSheetId, null>; label: string; icon: React.ReactNode }> = [
  { id: 'expr', label: '表情', icon: <Smile className="w-[18px] h-[18px]" /> },
  { id: 'tracking', label: '面捕', icon: <Video className="w-[18px] h-[18px]" /> },
  { id: 'speech', label: '说话', icon: <Volume2 className="w-[18px] h-[18px]" /> },
  { id: 'params', label: '参数', icon: <Sliders className="w-[18px] h-[18px]" /> },
  { id: 'parts', label: '图层', icon: <Layers className="w-[18px] h-[18px]" /> },
  { id: 'physics', label: '物理', icon: <Wind className="w-[18px] h-[18px]" /> },
];

export const MobileStudioChrome: React.FC<MobileStudioChromeProps> = React.memo(({
  activeCharacterId,
  onSelectCharacter,
  characterLoading = false,
  capabilities,
  characterProps,
  onToggleProp,
  onToggleAllProps,
  activeSheet,
  onChangeSheet,
  trackingMode,
  onChangeMode,
  renderOptions,
  onChangeRenderOptions,
  onResetView,
  theme,
  onToggleTheme,
  onSnapshot,
  fpsSpanRef,
  activeExpressionId,
  onSelectExpression,
  activeVowelId,
  onSelectVowel,
  trackingConfig,
  onChangeTrackingConfig,
  telemetry,
  cameraStarting,
  onToggleCamera,
  onCalibrate,
  onToggleAudioLipSync,
  audioActive,
  videoRef,
  overlayCanvasRef,
  params,
  onChangeParam,
  onResetParams,
  manifest,
  partStates,
  onChangePartState,
  physicsConfig,
  onChangePhysics,
  onExportRigJson,
}) => {
  const { locale, t, getModeLabel, getPartLabel } = useI18n();
  const [workshopOpen, setWorkshopOpen] = useState(false);
  const speechDict = useSpeechDict();
  const extras = useStudioExtras(locale);
  const [paramGroup, setParamGroup] = useState<ParamGroupId>('head');
  const [partFilter, setPartFilter] = useState<PartFilter>('all');
  const [previewPartId, setPreviewPartId] = useState<string | null>(null);
  const sheetDragStartY = useRef<number | null>(null);

  useEffect(() => {
    if (activeSheet) setWorkshopOpen(false);
  }, [activeSheet]);

  const currentBgIdx = BG_CYCLE.findIndex((b) => b.id === renderOptions.backgroundStyle);
  const nextBg = BG_CYCLE[(currentBgIdx + 1) % BG_CYCLE.length];

  const sortedParts: Live2DPartMeta[] = manifest
    ? [...manifest.parts]
        .sort((a, b) => b.zIndex - a.zIndex)
        .filter((p) => {
          if (partFilter === 'all') return true;
          if (partFilter === 'face') return p.group === 'face' || p.group === 'head';
          return p.group === partFilter;
        })
    : [];

  const activeParams = filterParamDefinitionsForCapabilities(paramGroup, capabilities);

  const showPiP = telemetry.active;
  const pipExpanded = activeSheet === 'tracking';

  const handleHeaderTouchStart = (e: React.TouchEvent) => {
    sheetDragStartY.current = e.touches[0].clientY;
  };

  const handleHeaderTouchEnd = (e: React.TouchEvent) => {
    if (sheetDragStartY.current === null) return;
    const dy = e.changedTouches[0].clientY - sheetDragStartY.current;
    sheetDragStartY.current = null;
    if (dy > 42) {
      onChangeSheet(null);
    }
  };

  return (
    <>
      {/* 1. Compact Apple HIG Mobile Top Bar */}
      <header
        className="fixed left-2.5 right-2.5 z-30 h-12 px-2.5 rounded-[16px] hig-material flex items-center justify-between gap-1.5"
        style={{ top: 'max(8px, env(safe-area-inset-top))' }}
      >
        <div className="flex items-center gap-1.5 min-w-0 overflow-x-auto">
          <div className="hidden sm:flex items-center">
            <BrandLinkWithGuide compact />
          </div>
          <CharacterSwitcher
            activeCharacterId={activeCharacterId}
            onSelectCharacter={onSelectCharacter}
            compact
            loading={characterLoading}
          />
          <span
            className="hidden sm:flex font-mono-num text-[10px] font-medium px-1.5 py-0.5 rounded-full items-center gap-1 shrink-0"
            style={{
              background: 'var(--md-sys-color-surface-container-high)',
              color: 'var(--md-sys-color-on-surface-variant)',
            }}
          >
            <span className="w-1.5 h-1.5 rounded-full" style={{ background: '#49C936' }} />
            <span ref={fpsSpanRef}>60</span>
          </span>
        </div>

        <div className="flex items-center gap-0.5 shrink-0">
          <button
            type="button"
            onClick={() =>
              onChangeRenderOptions({ showMeshWireframe: !renderOptions.showMeshWireframe })
            }
            aria-label={t.wireframe}
            className="md3-interactive w-8.5 h-8.5 rounded-full flex items-center justify-center cursor-pointer"
            style={{
              background: renderOptions.showMeshWireframe
                ? 'var(--md-sys-color-secondary-container)'
                : 'var(--md-sys-color-surface-container)',
              color: renderOptions.showMeshWireframe
                ? 'var(--md-sys-color-on-secondary-container)'
                : 'var(--md-sys-color-on-surface-variant)',
            }}
          >
            <Grid3X3 className="w-4 h-4" />
          </button>

          <button
            type="button"
            onClick={() => onChangeRenderOptions({ backgroundStyle: nextBg.id })}
            aria-label={t.switchBg}
            className="md3-interactive w-8.5 h-8.5 rounded-full flex items-center justify-center cursor-pointer"
            style={{
              background: 'var(--md-sys-color-surface-container)',
              color: 'var(--md-sys-color-on-surface-variant)',
            }}
          >
            <Layers className="w-4 h-4" />
          </button>

          <button
            type="button"
            onClick={onSnapshot}
            aria-label={t.snapshot}
            className="md3-interactive w-8.5 h-8.5 rounded-full flex items-center justify-center cursor-pointer"
            style={{
              background: 'var(--md-sys-color-primary-container)',
              color: 'var(--md-sys-color-on-primary-container)',
            }}
          >
            <Camera className="w-4 h-4" />
          </button>

          <a
            href={GITHUB_REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            aria-label={t.githubTooltip}
            title={t.githubTooltip}
            className="hidden sm:flex md3-interactive w-8.5 h-8.5 rounded-full items-center justify-center cursor-pointer"
            style={{
              background: 'var(--md-sys-color-surface-container)',
              color: 'var(--md-sys-color-on-surface)',
            }}
          >
            <GitHubLogoIcon className="w-4 h-4" />
          </a>

          <a
            href={BILIBILI_URL}
            target="_blank"
            rel="noopener noreferrer"
            aria-label={t.biliTooltip}
            title={t.biliTooltip}
            className="hidden sm:flex md3-interactive w-8.5 h-8.5 rounded-full items-center justify-center cursor-pointer"
            style={{
              background: 'var(--md-sys-color-surface-container)',
              color: 'var(--md-sys-color-on-surface)',
            }}
          >
            <BilibiliLogoIcon className="w-4 h-4" />
          </a>

          <a
            href={X_POST_URL}
            target="_blank"
            rel="noopener noreferrer"
            aria-label={t.xPostTooltip}
            title={t.xPostTooltip}
            className="hidden sm:flex md3-interactive w-8.5 h-8.5 rounded-full items-center justify-center cursor-pointer"
            style={{
              background: 'var(--md-sys-color-surface-container)',
              color: 'var(--md-sys-color-on-surface)',
            }}
          >
            <XLogoIcon className="w-3.5 h-3.5" />
          </a>

          <LanguageSwitcher compact />

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={t.toggleTheme}
            className="md3-interactive w-8.5 h-8.5 rounded-full flex items-center justify-center cursor-pointer"
            style={{
              background: 'var(--md-sys-color-surface-container)',
              color: 'var(--md-sys-color-on-surface)',
            }}
          >
            {theme === 'dark' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>
        </div>
      </header>

      {/* 2. Persistent Webcam / Privacy Landmarks Floating PiP (NEVER unmounts <video>!) */}
      <div
        onClick={() => {
          if (activeSheet !== 'tracking') onChangeSheet('tracking');
        }}
        className="fixed right-2.5 z-25 rounded-[14px] overflow-hidden transition-all duration-200"
        style={{
          top: 'calc(max(8px, env(safe-area-inset-top)) + 56px)',
          width: showPiP ? (pipExpanded ? '116px' : '96px') : '1px',
          height: showPiP ? (pipExpanded ? '72px' : '60px') : '1px',
          opacity: showPiP ? 1 : 0,
          pointerEvents: showPiP ? 'auto' : 'none',
          background:
            telemetry.active && trackingConfig.privacyMode
              ? 'radial-gradient(circle at 50% 45%, #162238 0%, #0a101c 100%)'
              : 'var(--md-sys-color-surface-container-highest)',
          border: showPiP ? '1px solid var(--hig-glass-border)' : 'none',
          boxShadow: showPiP ? 'var(--hig-shadow-md)' : 'none',
        }}
      >
        <video
          ref={videoRef}
          playsInline
          autoPlay
          muted
          className="w-full h-full object-cover"
          style={{
            transform: trackingConfig.mirror ? 'scaleX(-1)' : 'none',
            opacity: telemetry.active && !trackingConfig.privacyMode ? 1 : 0,
          }}
        />
        <canvas
          ref={overlayCanvasRef}
          width={240}
          height={150}
          className="absolute inset-0 w-full h-full pointer-events-none"
          style={{
            transform: trackingConfig.mirror ? 'scaleX(-1)' : 'none',
            opacity:
              telemetry.active && (trackingConfig.showLandmarks || trackingConfig.privacyMode)
                ? 1
                : 0,
          }}
        />
        {telemetry.active && (
          <div
            className="absolute top-1 left-1 px-1.5 py-0.5 rounded-full text-[9px] font-mono-num font-semibold flex items-center gap-1"
            style={{
              background: 'rgba(10, 16, 28, 0.72)',
              color: telemetry.faceDetected ? '#6EF24C' : '#FFB4AB',
            }}
          >
            <span
              className="w-1.5 h-1.5 rounded-full"
              style={{ background: telemetry.faceDetected ? '#6EF24C' : '#FFB4AB' }}
            />
            {trackingConfig.privacyMode ? t.privacy : telemetry.faceDetected ? `${telemetry.fps || 30}` : t.waitingFace}
          </div>
        )}
        {!telemetry.active && showPiP && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-1">
            <VideoOff className="w-3.5 h-3.5 text-[var(--md-sys-color-on-surface-variant)] opacity-70" />
            <span className="text-[9.5px] text-[var(--md-sys-color-on-surface-variant)]">
              {t.cameraOffShort}
            </span>
          </div>
        )}
      </div>

      {!activeSheet && (
        <WorkshopShelf placement="mobile" onOpenChange={setWorkshopOpen} />
      )}

      {/* 3. Quick Floating Mode Switcher Pill (visible when no bottom sheet is open) */}
      {!activeSheet && !workshopOpen && (
        <div
          className="fixed left-1/2 -translate-x-1/2 z-20 flex items-center gap-1.5"
          style={{ bottom: 'calc(max(10px, env(safe-area-inset-bottom)) + 68px)' }}
        >
          <div
            className="flex items-center p-1 rounded-full hig-material gap-0.5"
            role="tablist"
            aria-label={t.trackingMode}
          >
            {MODE_ITEMS.map((item) => {
              const active = trackingMode === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onChangeMode(item.id)}
                  className="md3-interactive flex items-center gap-1 px-3 h-8 rounded-full text-[11.5px] font-medium cursor-pointer whitespace-nowrap"
                  style={{
                    background: active ? 'var(--md-sys-color-primary)' : 'transparent',
                    color: active
                      ? 'var(--md-sys-color-on-primary)'
                      : 'var(--md-sys-color-on-surface-variant)',
                  }}
                >
                  {item.icon}
                  <span>{getModeLabel(item.id, true)}</span>
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={onResetView}
            aria-label={t.recenter}
            className="md3-interactive w-10 h-10 rounded-full hig-material flex items-center justify-center cursor-pointer shrink-0"
            style={{ color: 'var(--md-sys-color-on-surface)' }}
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* 4. Non-Blocking Translucent Bottom Sheet (Character stays visible above!) */}
      {activeSheet && (
        <section
          aria-label={t.controlPanel}
          className="fixed left-2.5 right-2.5 z-25 rounded-[22px] hig-material-elevated mobile-sheet-enter flex flex-col overflow-hidden"
          style={{
            bottom: 'calc(max(10px, env(safe-area-inset-bottom)) + 66px)',
            maxHeight: '42dvh',
          }}
        >
          {/* Apple HIG Grab Handle + Sheet Header (swipe down to dismiss) */}
          <div
            className="pt-2 pb-1.5 px-3.5 border-b flex flex-col gap-1.5 shrink-0 touch-none"
            style={{ borderColor: 'var(--hig-separator)' }}
            onTouchStart={handleHeaderTouchStart}
            onTouchEnd={handleHeaderTouchEnd}
          >
            <div className="w-9 h-1 rounded-full mx-auto bg-[var(--md-sys-color-outline)] opacity-35" />
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <h2 className="text-[13px] font-semibold">
                  {activeSheet === 'expr' && t.expressionsTitle}
                  {activeSheet === 'tracking' && t.liveTracking}
                  {activeSheet === 'speech' && speechDict.title}
                  {activeSheet === 'params' && t.tabParams}
                  {activeSheet === 'parts' && `${t.layersCount} (${sortedParts.length})`}
                  {activeSheet === 'physics' && t.physicsEngine}
                </h2>
                {activeSheet === 'tracking' && telemetry.active && (
                  <span
                    className="font-mono-num text-[10px] font-semibold px-2 py-0.5 rounded-full flex items-center gap-1"
                    style={{
                      background: telemetry.faceDetected
                        ? 'var(--md-sys-color-tertiary-container)'
                        : 'var(--md-sys-color-error-container)',
                      color: telemetry.faceDetected
                        ? 'var(--md-sys-color-on-tertiary-container)'
                        : 'var(--md-sys-color-on-error-container)',
                    }}
                  >
                    {telemetry.faceDetected ? (
                      <>
                        <CheckCircle2 className="w-3 h-3" />
                        {telemetry.fps > 0 ? `${telemetry.fps} FPS` : t.captured}
                      </>
                    ) : (
                      t.waitingFace
                    )}
                  </span>
                )}
              </div>

              <div className="flex items-center gap-1.5">
                {activeSheet === 'params' && (
                  <button
                    type="button"
                    onClick={onResetParams}
                    className="md3-interactive flex items-center gap-1 px-2.5 h-7 rounded-full text-[11px] font-medium cursor-pointer"
                    style={{
                      background: 'var(--md-sys-color-surface-container-high)',
                      color: 'var(--md-sys-color-on-surface)',
                    }}
                  >
                    <RotateCcw className="w-3 h-3" />
                    <span>{t.reset}</span>
                  </button>
                )}
                {activeSheet === 'parts' && (
                  <button
                    type="button"
                    onClick={onExportRigJson}
                    className="md3-interactive flex items-center gap-1 px-2.5 h-7 rounded-full text-[11px] font-medium cursor-pointer"
                    style={{
                      background: 'var(--md-sys-color-primary-container)',
                      color: 'var(--md-sys-color-on-primary-container)',
                    }}
                  >
                    <Download className="w-3 h-3" />
                    <span>{t.exportJson}</span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => onChangeSheet(null)}
                  aria-label={t.closePanel}
                  className="md3-interactive w-7 h-7 rounded-full flex items-center justify-center cursor-pointer"
                  style={{
                    background: 'var(--md-sys-color-surface-container-high)',
                    color: 'var(--md-sys-color-on-surface-variant)',
                  }}
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          </div>

          {/* Sheet Scrollable Content */}
          <div className="flex-1 overflow-y-auto studio-scroll p-3 overscroll-contain">
            {/* TAB: Expressions & AIUEO */}
            {activeSheet === 'expr' && (
              <div className="flex flex-col gap-3">
                <div className="grid grid-cols-4 gap-1.5">
                  {EXPRESSION_PRESETS.map((preset) => {
                    const active = activeExpressionId === preset.id;
                    return (
                      <button
                        key={preset.id}
                        type="button"
                        onClick={() => onSelectExpression(preset.id)}
                        className="md3-interactive h-10 px-1.5 rounded-[12px] text-[12px] font-medium cursor-pointer flex items-center justify-center truncate"
                        style={{
                          background: active
                            ? 'var(--md-sys-color-primary-container)'
                            : 'var(--md-sys-color-surface-container)',
                          color: active
                            ? 'var(--md-sys-color-on-primary-container)'
                            : 'var(--md-sys-color-on-surface)',
                          border: active
                            ? '1px solid var(--md-sys-color-primary)'
                            : '1px solid var(--md-sys-color-outline-variant)',
                        }}
                      >
                        {t.exprNames[preset.id] ?? preset.nameZh}
                      </button>
                    );
                  })}
                </div>

                <div className="flex flex-col gap-1.5">
                  <span className="text-[11px] font-medium text-[var(--md-sys-color-on-surface-variant)]">
                    {t.vowelsAiueo}
                  </span>
                  <div className="grid grid-cols-6 gap-1.5">
                    {VOWEL_PRESETS.map((v) => {
                      const active = activeVowelId === v.id;
                      return (
                        <button
                          key={v.id}
                          type="button"
                          onClick={() => onSelectVowel(v)}
                          className="md3-interactive h-10 rounded-[11px] text-[11.5px] font-semibold flex items-center justify-center cursor-pointer truncate px-0.5"
                          style={{
                            background: active
                              ? 'var(--md-sys-color-secondary-container)'
                              : 'var(--md-sys-color-surface-container)',
                            color: active
                              ? 'var(--md-sys-color-on-secondary-container)'
                              : 'var(--md-sys-color-on-surface)',
                            border: active
                              ? '1px solid var(--md-sys-color-secondary)'
                              : '1px solid var(--md-sys-color-outline-variant)',
                          }}
                        >
                          {v.id === 'REST' ? t.vowelRest : v.label}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {characterProps.length > 0 && (() => {
                  const activeCount = characterProps.filter((p) => partStates[p.id]?.visible).length;
                  const allOn = activeCount === characterProps.length;
                  return (
                    <div className="flex flex-col gap-1.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[11px] font-medium text-[var(--md-sys-color-on-surface-variant)]">
                          {extras.propsTitle}
                          {activeCount > 0 ? ` (${activeCount}/${characterProps.length})` : ''}
                        </span>
                        <button
                          type="button"
                          onClick={() => onToggleAllProps(!allOn)}
                          className="md3-interactive px-2.5 py-0.5 rounded-full text-[10.5px] font-semibold cursor-pointer"
                          style={{
                            background: allOn
                              ? 'var(--md-sys-color-secondary-container)'
                              : 'var(--md-sys-color-primary-container)',
                            color: allOn
                              ? 'var(--md-sys-color-on-secondary-container)'
                              : 'var(--md-sys-color-on-primary-container)',
                          }}
                        >
                          {allOn ? extras.propsAllOff : extras.propsAllOn}
                        </button>
                      </div>
                      <div className="grid grid-cols-2 gap-1.5">
                        {characterProps.map((prop) => {
                          const active = !!partStates[prop.id]?.visible;
                          const label = resolvePropLabel(prop, locale);
                          return (
                            <button
                              key={prop.id}
                              type="button"
                              aria-pressed={active}
                              onClick={() => onToggleProp(prop.id)}
                              className="md3-interactive h-9 px-2.5 rounded-[11px] text-[11.5px] font-medium cursor-pointer flex items-center gap-1.5 truncate"
                              style={{
                                background: active
                                  ? 'var(--md-sys-color-tertiary-container)'
                                  : 'var(--md-sys-color-surface-container)',
                                color: active
                                  ? 'var(--md-sys-color-on-tertiary-container)'
                                  : 'var(--md-sys-color-on-surface)',
                                border: active
                                  ? '1px solid var(--md-sys-color-tertiary)'
                                  : '1px solid var(--md-sys-color-outline-variant)',
                              }}
                            >
                              <span className="text-[13px] leading-none shrink-0" aria-hidden="true">
                                {prop.icon}
                              </span>
                              <span className="truncate">{label}</span>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  );
                })()}
              </div>
            )}

            {/* TAB: Real-Time Face Tracking */}
            {activeSheet === 'tracking' && (
              <div className="flex flex-col gap-2.5">
                {telemetry.error && (
                  <div
                    className="flex items-start gap-1.5 p-2 rounded-[11px] text-[11px]"
                    style={{
                      background: 'var(--md-sys-color-error-container)',
                      color: 'var(--md-sys-color-on-error-container)',
                    }}
                  >
                    <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                    <span>{telemetry.error}</span>
                  </div>
                )}

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={onToggleCamera}
                    disabled={cameraStarting}
                    className="md3-interactive flex-1 h-10 rounded-full text-[13px] font-semibold flex items-center justify-center gap-1.5 cursor-pointer"
                    style={{
                      background: telemetry.active
                        ? 'var(--md-sys-color-error-container)'
                        : 'var(--md-sys-color-primary)',
                      color: telemetry.active
                        ? 'var(--md-sys-color-on-error-container)'
                        : 'var(--md-sys-color-on-primary)',
                      opacity: cameraStarting ? 0.7 : 1,
                    }}
                  >
                    {telemetry.active ? <VideoOff className="w-4 h-4" /> : <Video className="w-4 h-4" />}
                    <span>
                      {cameraStarting ? t.startingCamera : telemetry.active ? t.stopTracking : t.startFrontTracking}
                    </span>
                  </button>
                </div>

                <div className="grid grid-cols-4 gap-1.5">
                  <button
                    type="button"
                    onClick={() =>
                      onChangeTrackingConfig({ privacyMode: !trackingConfig.privacyMode })
                    }
                    className="md3-interactive h-11 rounded-[12px] flex flex-col items-center justify-center gap-0.5 text-[10.5px] font-medium cursor-pointer"
                    style={{
                      background: trackingConfig.privacyMode
                        ? 'var(--md-sys-color-primary-container)'
                        : 'var(--md-sys-color-surface-container)',
                      color: trackingConfig.privacyMode
                        ? 'var(--md-sys-color-on-primary-container)'
                        : 'var(--md-sys-color-on-surface)',
                      border: '1px solid var(--md-sys-color-outline-variant)',
                    }}
                  >
                    <Shield className="w-3.5 h-3.5" />
                    <span className="truncate max-w-full px-0.5">{t.privacy}</span>
                  </button>

                  <button
                    type="button"
                    onClick={onCalibrate}
                    disabled={!telemetry.active}
                    className="md3-interactive h-11 rounded-[12px] flex flex-col items-center justify-center gap-0.5 text-[10.5px] font-medium cursor-pointer disabled:opacity-40"
                    style={{
                      background: 'var(--md-sys-color-surface-container)',
                      color: 'var(--md-sys-color-on-surface)',
                      border: '1px solid var(--md-sys-color-outline-variant)',
                    }}
                  >
                    <Crosshair className="w-3.5 h-3.5" />
                    <span className="truncate max-w-full px-0.5">{t.calibrate}</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => onChangeTrackingConfig({ mirror: !trackingConfig.mirror })}
                    className="md3-interactive h-11 rounded-[12px] flex flex-col items-center justify-center gap-0.5 text-[10.5px] font-medium cursor-pointer"
                    style={{
                      background: trackingConfig.mirror
                        ? 'var(--md-sys-color-secondary-container)'
                        : 'var(--md-sys-color-surface-container)',
                      color: trackingConfig.mirror
                        ? 'var(--md-sys-color-on-secondary-container)'
                        : 'var(--md-sys-color-on-surface)',
                      border: '1px solid var(--md-sys-color-outline-variant)',
                    }}
                  >
                    <FlipHorizontal2 className="w-3.5 h-3.5" />
                    <span className="truncate max-w-full px-0.5">{t.mirror}</span>
                  </button>

                  <button
                    type="button"
                    onClick={onToggleAudioLipSync}
                    className="md3-interactive h-11 rounded-[12px] flex flex-col items-center justify-center gap-0.5 text-[10.5px] font-medium cursor-pointer"
                    style={{
                      background: audioActive
                        ? 'var(--md-sys-color-tertiary-container)'
                        : 'var(--md-sys-color-surface-container)',
                      color: audioActive
                        ? 'var(--md-sys-color-on-tertiary-container)'
                        : 'var(--md-sys-color-on-surface)',
                      border: '1px solid var(--md-sys-color-outline-variant)',
                    }}
                  >
                    {audioActive ? <Mic className="w-3.5 h-3.5" /> : <MicOff className="w-3.5 h-3.5" />}
                    <span className="truncate max-w-full px-0.5">{t.audioLipSync}</span>
                  </button>
                </div>

                {telemetry.active && (
                  <div
                    className="grid grid-cols-3 gap-1 p-1.5 rounded-[12px] text-center"
                    style={{ background: 'var(--md-sys-color-surface-container)' }}
                  >
                    <div>
                      <div className="text-[9px] text-[var(--md-sys-color-on-surface-variant)]">YAW</div>
                      <div className="font-mono-num text-[11px] font-semibold">
                        {telemetry.headYaw.toFixed(1)}°
                      </div>
                    </div>
                    <div>
                      <div className="text-[9px] text-[var(--md-sys-color-on-surface-variant)]">PITCH</div>
                      <div className="font-mono-num text-[11px] font-semibold">
                        {telemetry.headPitch.toFixed(1)}°
                      </div>
                    </div>
                    <div>
                      <div className="text-[9px] text-[var(--md-sys-color-on-surface-variant)]">ROLL</div>
                      <div className="font-mono-num text-[11px] font-semibold">
                        {telemetry.headRoll.toFixed(1)}°
                      </div>
                    </div>
                  </div>
                )}

                <div className="flex flex-col gap-0.5">
                  <StudioSlider
                    label={t.smoothing}
                    value={trackingConfig.smoothing}
                    min={0.05}
                    max={0.85}
                    step={0.02}
                    defaultValue={0.35}
                    onChange={(v) => onChangeTrackingConfig({ smoothing: v })}
                  />
                  <StudioSlider
                    label={t.headGain}
                    value={trackingConfig.headSensitivity}
                    min={0.5}
                    max={2.0}
                    step={0.05}
                    defaultValue={1.15}
                    onChange={(v) => onChangeTrackingConfig({ headSensitivity: v })}
                  />
                  <StudioSlider
                    label={t.exprGain}
                    value={trackingConfig.mouthSensitivity}
                    min={0.5}
                    max={2.0}
                    step={0.05}
                    defaultValue={1.15}
                    onChange={(v) => onChangeTrackingConfig({ mouthSensitivity: v, eyeSensitivity: v })}
                  />
                </div>
              </div>
            )}

            {/* TAB: Speech (TTS 朗读 + 口型同步) */}
            {activeSheet === 'speech' && <SpeechPanel />}

            {/* TAB: Parameters (Categorized horizontal pills for fast thumb navigation) */}
            {activeSheet === 'params' && (
              <div className="flex flex-col gap-2">
                <div className="flex items-center gap-1 overflow-x-auto pb-1 no-scrollbar">
                  {PARAM_GROUPS.map((g) => {
                    const active = paramGroup === g.id;
                    return (
                      <button
                        key={g.id}
                        type="button"
                        onClick={() => setParamGroup(g.id)}
                        className="md3-interactive px-3 h-7.5 rounded-full text-[11.5px] font-medium shrink-0 cursor-pointer"
                        style={{
                          background: active
                            ? 'var(--md-sys-color-primary-container)'
                            : 'var(--md-sys-color-surface-container)',
                          color: active
                            ? 'var(--md-sys-color-on-primary-container)'
                            : 'var(--md-sys-color-on-surface-variant)',
                          border: active
                            ? '1px solid var(--md-sys-color-primary)'
                            : '1px solid var(--md-sys-color-outline-variant)',
                        }}
                      >
                        {t.paramGroups[g.id]}
                      </button>
                    );
                  })}
                </div>

                <div className="flex flex-col gap-0.5">
                  {activeParams.map((def) => (
                    <StudioSlider
                      key={def.id}
                      label={t.paramLabels[def.id] ?? def.labelZh}
                      value={params[def.id]}
                      min={def.min}
                      max={def.max}
                      step={def.step}
                      defaultValue={def.defaultValue}
                      unit={def.unit}
                      readOnly={def.readOnlyPhysics}
                      onChange={(v) => onChangeParam(def.id, v)}
                    />
                  ))}
                </div>
              </div>
            )}

            {/* TAB: Parts / Layers */}
            {activeSheet === 'parts' && (
              <div className="flex flex-col gap-2">
                <div className="flex items-center gap-1 overflow-x-auto pb-1">
                  {PART_FILTERS.map((f) => {
                    const active = partFilter === f.id;
                    return (
                      <button
                        key={f.id}
                        type="button"
                        onClick={() => setPartFilter(f.id)}
                        className="md3-interactive px-3 h-7.5 rounded-full text-[11.5px] font-medium shrink-0 cursor-pointer"
                        style={{
                          background: active
                            ? 'var(--md-sys-color-secondary-container)'
                            : 'var(--md-sys-color-surface-container)',
                          color: active
                            ? 'var(--md-sys-color-on-secondary-container)'
                            : 'var(--md-sys-color-on-surface-variant)',
                          border: '1px solid var(--md-sys-color-outline-variant)',
                        }}
                      >
                        {f.id === 'all'
                          ? t.filterAll
                          : f.id === 'face'
                            ? t.filterFace
                            : f.id === 'hair'
                              ? t.filterHair
                              : f.id === 'body'
                                ? t.filterBody
                                : t.filterAccessory}
                      </button>
                    );
                  })}
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                  {sortedParts.map((part) => {
                    const st = partStates[part.id] ?? { visible: true, opacity: 1 };
                    return (
                      <div
                        key={part.id}
                        className="p-2 rounded-[12px] flex items-center gap-2.5"
                        style={{
                          background: 'var(--md-sys-color-surface-container-low)',
                          border: '1px solid var(--md-sys-color-outline-variant)',
                          opacity: st.visible ? 1 : 0.52,
                        }}
                      >
                        <button
                          type="button"
                          onClick={() => setPreviewPartId(part.id)}
                          aria-label={t.previewLayer}
                          className="w-9 h-9 rounded-[8px] checker-backdrop overflow-hidden flex items-center justify-center shrink-0 cursor-pointer"
                          style={{ border: '1px solid var(--md-sys-color-outline-variant)' }}
                        >
                          <img
                            src={part.src}
                            alt={getPartLabel(part)}
                            className="max-w-full max-h-full object-contain"
                          />
                        </button>
                        <div className="flex-1 min-w-0">
                          <div
                            onClick={() => setPreviewPartId(part.id)}
                            className="flex items-center gap-1 cursor-pointer"
                          >
                            <span className="text-[12px] font-medium truncate">
                              {getPartLabel(part)}
                            </span>
                            <span className="font-mono-num text-[10px] text-[var(--md-sys-color-on-surface-variant)] shrink-0">
                              Z{part.zIndex}
                            </span>
                          </div>
                          {st.visible && (
                            <input
                              type="range"
                              className="studio-slider"
                              min={0}
                              max={1}
                              step={0.02}
                              value={st.opacity}
                              onChange={(e) =>
                                onChangePartState(part.id, { opacity: parseFloat(e.target.value) })
                              }
                            />
                          )}
                        </div>
                        <button
                          type="button"
                          onClick={() => setPreviewPartId(part.id)}
                          aria-label={t.previewLayer}
                          className="md3-interactive w-8 h-8 rounded-full flex items-center justify-center cursor-pointer shrink-0"
                          style={{
                            background: 'var(--md-sys-color-surface-container)',
                            color: 'var(--md-sys-color-on-surface-variant)',
                          }}
                        >
                          <ZoomIn className="w-3.5 h-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => onChangePartState(part.id, { visible: !st.visible })}
                          className="md3-interactive w-8 h-8 rounded-full flex items-center justify-center cursor-pointer shrink-0"
                          style={{
                            background: st.visible
                              ? 'var(--md-sys-color-surface-container-high)'
                              : 'transparent',
                            color: st.visible
                              ? 'var(--md-sys-color-on-surface)'
                              : 'var(--md-sys-color-outline)',
                          }}
                        >
                          {st.visible ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                        </button>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* TAB: Physics */}
            {activeSheet === 'physics' && (
              <div className="flex flex-col gap-2.5">
                <div className="grid grid-cols-2 gap-1.5">
                  {(
                    [
                      { key: 'enabled', title: t.physicsEngine },
                      { key: 'breathEnabled', title: t.autoBreath },
                      { key: 'autoBlink', title: t.autoBlink },
                      { key: 'ledPulse', title: t.ledGlow },
                    ] as const
                  ).map((item) => {
                    const on = physicsConfig[item.key];
                    return (
                      <button
                        key={item.key}
                        type="button"
                        role="switch"
                        aria-checked={on}
                        onClick={() => onChangePhysics({ [item.key]: !on })}
                        className="md3-interactive px-3 h-10 rounded-[12px] flex items-center justify-between gap-2 cursor-pointer"
                        style={{
                          background: on
                            ? 'var(--md-sys-color-primary-container)'
                            : 'var(--md-sys-color-surface-container)',
                          color: on
                            ? 'var(--md-sys-color-on-primary-container)'
                            : 'var(--md-sys-color-on-surface)',
                          border: on
                            ? '1px solid var(--md-sys-color-primary)'
                            : '1px solid var(--md-sys-color-outline-variant)',
                        }}
                      >
                        <span className="text-[12px] font-medium">{item.title}</span>
                        <span
                          className="w-2 h-2 rounded-full"
                          style={{
                            background: on
                              ? 'var(--md-sys-color-primary)'
                              : 'var(--md-sys-color-outline)',
                          }}
                        />
                      </button>
                    );
                  })}
                </div>

                <div className="flex flex-col gap-0.5">
                  <StudioSlider
                    label={t.eyeJelly}
                    value={physicsConfig.eyeJellyIntensity}
                    min={0}
                    max={2.0}
                    step={0.05}
                    defaultValue={1.15}
                    onChange={(v) => onChangePhysics({ eyeJellyIntensity: v })}
                  />
                  <StudioSlider
                    label={t.clothIntensity}
                    value={physicsConfig.clothIntensity}
                    min={0}
                    max={2.0}
                    step={0.05}
                    defaultValue={1.15}
                    onChange={(v) => onChangePhysics({ clothIntensity: v })}
                  />
                  <StudioSlider
                    label={t.hairStiffness}
                    value={physicsConfig.hairStiffness}
                    min={0.2}
                    max={2.0}
                    step={0.05}
                    defaultValue={1.0}
                    onChange={(v) => onChangePhysics({ hairStiffness: v })}
                  />
                  <StudioSlider
                    label={t.hairDamping}
                    value={physicsConfig.hairDamping}
                    min={0.2}
                    max={1.5}
                    step={0.05}
                    defaultValue={0.72}
                    onChange={(v) => onChangePhysics({ hairDamping: v })}
                  />
                  <StudioSlider
                    label={t.earBounce}
                    value={physicsConfig.earBounce}
                    min={0}
                    max={2.0}
                    step={0.05}
                    defaultValue={1.1}
                    onChange={(v) => onChangePhysics({ earBounce: v })}
                  />
                </div>
              </div>
            )}
          </div>
        </section>
      )}

      {/* 5. MD3 Floating Bottom Navigation Dock */}
      <nav
        aria-label={t.mobileToolbar}
        className="fixed left-2.5 right-2.5 z-30 h-[56px] px-1.5 rounded-[20px] hig-material grid grid-cols-6 items-center"
        style={{ bottom: 'max(10px, env(safe-area-inset-bottom))' }}
      >
        {DOCK_TABS.map((tabItem) => {
          const active = activeSheet === tabItem.id;
          const dockLabel =
            tabItem.id === 'expr'
              ? t.expressions
              : tabItem.id === 'tracking'
                ? t.tracking
                : tabItem.id === 'speech'
                  ? speechDict.tab
                  : tabItem.id === 'params'
                    ? t.tabParams
                    : tabItem.id === 'parts'
                      ? t.tabParts
                      : t.tabPhysics;
          return (
            <button
              key={tabItem.id}
              type="button"
              onClick={() => onChangeSheet(active ? null : tabItem.id)}
              className="md3-interactive h-full flex flex-col items-center justify-center gap-0.5 cursor-pointer relative"
              style={{
                color: active
                  ? 'var(--md-sys-color-primary)'
                  : 'var(--md-sys-color-on-surface-variant)',
              }}
            >
              <span
                className="w-12 h-7 rounded-full flex items-center justify-center transition-colors relative"
                style={{
                  background: active
                    ? 'var(--md-sys-color-primary-container)'
                    : 'transparent',
                  color: active
                    ? 'var(--md-sys-color-on-primary-container)'
                    : 'inherit',
                }}
              >
                {tabItem.icon}
                {tabItem.id === 'tracking' && telemetry.active && (
                  <span
                    className="absolute top-1 right-2.5 w-2 h-2 rounded-full"
                    style={{ background: telemetry.faceDetected ? '#49C936' : '#BA1A1A' }}
                  />
                )}
              </span>
              <span className="text-[10.5px] font-medium leading-none truncate max-w-full px-0.5">
                {dockLabel}
              </span>
            </button>
          );
        })}
      </nav>

      <PartPreviewModal
        parts={sortedParts}
        activePartId={previewPartId}
        onSelectPart={setPreviewPartId}
        onClose={() => setPreviewPartId(null)}
      />
    </>
  );
});
