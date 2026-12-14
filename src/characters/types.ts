import type { Live2DPartMeta } from '../types/live2d';

declare const CHARACTER_ID_BRAND: unique symbol;

/** Branded character identifier created exclusively by the pack registry boundary. */
export type CharacterId = string & { readonly [CHARACTER_ID_BRAND]: true };

export type PackLocale = 'zh-CN' | 'zh-TW' | 'en' | 'ja' | 'ko';

export interface CharacterPackCopy {
  name: string;
  studioTitle: string;
  tagline: string;
  featureHint: string;
  keywords: string;
}

export interface CharacterRenderConfig {
  bangsShadow: {
    alpha: number;
    offsetY: number;
  };
}

export interface CharacterAvatarConfig {
  candidates: readonly string[];
  badgeStyle: 'icon' | 'portrait';
}

export type PropAttachAnchor =
  | 'head'
  | 'face'
  | 'head_float'
  | 'hand_R'
  | 'hand_L'
  | 'pose_arm_R'
  | 'pose_arm_L'
  | 'shoulder_R'
  | 'shoulder_L';

export interface CharacterPropSpec {
  readonly id: string;
  readonly icon: string;
  readonly attach: PropAttachAnchor;
  readonly label: Partial<Record<PackLocale, string>> & {
    readonly 'zh-CN': string;
    readonly en: string;
  };
  readonly keywords: string;
  /** Optional part IDs automatically hidden while this prop/pose is active (e.g. hide lowered arm_R during raised pose). */
  readonly hidesParts?: readonly string[];
  /** Optional companion prop IDs toggled together when activating/deactivating a composite pose action. */
  readonly alsoShowsParts?: readonly string[];
  /** Optional expression/head pose parameter targets smoothly applied while this action is active. */
  readonly poseParams?: Readonly<Record<string, number>>;
}

export interface CharacterPack {
  readonly schema: 1;
  readonly id: CharacterId;
  readonly order: number;
  readonly accent: string;
  readonly assetBase: string;
  readonly rigUrl: string;
  readonly avatar: CharacterAvatarConfig;
  readonly render: CharacterRenderConfig;
  readonly props: readonly CharacterPropSpec[];
  readonly license: string;
  readonly i18n: Partial<Record<PackLocale, CharacterPackCopy>> & {
    readonly 'zh-CN': CharacterPackCopy;
    readonly en: CharacterPackCopy;
  };
}

/** Capabilities derived purely from a loaded rig's parts — never hardcoded per character. */
export interface RigCapabilities {
  readonly ledGlow: boolean;
  readonly whaleTail: boolean;
  readonly headFins: boolean;
  readonly catEars: boolean;
  readonly starryEyes: boolean;
}

/** Normalized schema-2 RigManifest with guaranteed pixel-space anchors and part pivots. */
export interface ParsedRigManifest {
  readonly schema: 2;
  readonly packId: CharacterId;
  readonly contentHash: string;
  readonly modelName: string;
  readonly version: string;
  readonly canvasWidth: number;
  readonly canvasHeight: number;
  readonly headPivot: readonly [number, number];
  readonly neckPivot: readonly [number, number];
  readonly eyeLCenter: readonly [number, number];
  readonly eyeRCenter: readonly [number, number];
  readonly mouthCenter: readonly [number, number];
  readonly parts: Live2DPartMeta[];
  readonly capabilities: RigCapabilities;
}
