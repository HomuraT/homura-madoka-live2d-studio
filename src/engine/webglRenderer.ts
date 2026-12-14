import {
  PARAM_DEFINITIONS,
  type CharacterRenderConfig,
  type Live2DPartMeta,
  type ParamId,
  type ParamValues,
  type RenderOptions,
  type RigManifest,
} from '../types/live2d';
import { resolveCanvasPixelCoords } from '../types/petBridge';
import { evalBezierPath1D, evalCubicWarpDeltaInto } from './bezierWarp';

const enum PartRole {
  BODY_INNER = 0,
  BODY_GENERIC = 1,
  JACKET_TORSO = 2,
  SKIRT_PLEATED = 3,
  CLOTH_SWAY = 4,
  STRAP = 5,
  HIP_POUCH = 6,
  WAIST_RIBBON = 7,
  RIBBON = 8,
  WHALE_TAIL = 9,
  ARM_LIMB = 10,
  LOWER_BODY = 11,
  CHEST_ACCESSORY = 12,
  NECK_SHADOW = 13,
  TWINTAIL = 14,
  BUTTERFLY = 15,
  BACK_HAIR_WARP = 16,
  HAIR_BACK_STRAND = 17,
  CAT_EAR = 18,
  HEAD_FIN = 19,
  MAID_HEADDRESS = 20,
  EAR = 21,
  FACE_BASE = 22,
  FACE_EXTRA = 23,
  BLUSH = 24,
  NOSE = 25,
  EYE_SCLERA = 26,
  EYE_IRIS = 27,
  EYE_HIGHLIGHT_MAIN = 28,
  EYE_HIGHLIGHT_SUB = 29,
  EYE_STARRY = 30,
  EYE_LASHES_UPPER = 31,
  EYE_LASHES_LOWER = 32,
  EYE_CREASE = 33,
  EYE_CLOSED = 34,
  EYE_GENERIC = 35,
  BROW = 36,
  MOUTH_CLOSED = 37,
  MOUTH_POUT = 38,
  MOUTH_CAVITY = 39,
  MOUTH_TEETH = 40,
  MOUTH_TONGUE = 41,
  MOUTH_GENERIC = 42,
  HAIR_SIDE = 43,
  HAIR_BANGS = 44,
  AHOGE = 45,
  PROP_HEAD = 46,
  PROP_FACE = 47,
  PROP_HAND = 48,
  PROP_POSE_ARM = 49,
  PROP_FLOAT = 50,
  FALLBACK_HEAD = 51,
  FALLBACK_BODY = 52,
}

const PARAM_KEYS: readonly ParamId[] = PARAM_DEFINITIONS.map((d) => d.id);

const DEFAULT_RENDER_CONFIG: CharacterRenderConfig = {
  bangsShadow: { alpha: 0.2, offsetY: 11 },
};

interface TailSpineMetrics {
  rootX: number;
  rootY: number;
  dirX: number;
  dirY: number;
  perpX: number;
  perpY: number;
  maxProj: number;
}

interface UnifiedRigAnchors {
  headBase0X: number;
  headBase0Y: number;
  neckBase0X: number;
  neckBase0Y: number;
  tailSpine: TailSpineMetrics;
  hasSkirtBounds: boolean;
  skirtX: number;
  skirtY: number;
  skirtW: number;
  skirtH: number;
  hasBackHairBounds: boolean;
  backHairTopY: number;
  backHairH: number;
  hasBangsBounds: boolean;
  bangsTopY: number;
  bangsH: number;
  hasSideHairL: boolean;
  sideHairLRootX: number;
  sideHairLRootY: number;
  sideHairLTopY: number;
  sideHairLH: number;
  hasSideHairR: boolean;
  sideHairRRootX: number;
  sideHairRRootY: number;
  sideHairRTopY: number;
  sideHairRH: number;
  hasArmL: boolean;
  armLRootX: number;
  armLRootY: number;
  armLTopY: number;
  armLH: number;
  hasArmR: boolean;
  armRRootX: number;
  armRRootY: number;
  armRTopY: number;
  armRH: number;
  hasHeadFinL: boolean;
  headFinLRootX: number;
  headFinLRootY: number;
  hasHeadFinR: boolean;
  headFinRRootX: number;
  headFinRRootY: number;
  hasHeaddressBase: boolean;
  headdressRootX: number;
  headdressRootY: number;
  eyeLScleraH: number;
  eyeRScleraH: number;
}

interface LoadedPart {
  meta: Live2DPartMeta;
  role: PartRole;
  sideSign: number; // +1 = L, -1 = R, 0 = neutral
  isExactId: boolean;
  isBowHead: boolean;
  isNeckSubPart: boolean;
  isIrisGlow: boolean;
  isTailGlow: boolean;
  isSkirtPanel: boolean;
  isSkirtRibbon: boolean;
  hashPhase: number; // [-1, 1] deterministic phase offset for multi-strand hair/panels
  rootX: number; // Resolved canvas-pixel pivot X
  rootY: number; // Resolved canvas-pixel pivot Y
  texture: WebGLTexture;
  vertexBuffer: WebGLBuffer;
  uvBuffer: WebGLBuffer;
  indexBuffer: WebGLBuffer;
  wireIndexBuffer: WebGLBuffer;
  vao: WebGLVertexArrayObject;
  wireVao: WebGLVertexArrayObject;
  indexCount: number;
  wireIndexCount: number;
  basePositions: Float32Array;
  deformedPositions: Float32Array;
  uvs: Float32Array;
  // Live per-frame shader outputs stored in-place (zero object/Map allocation)
  liveOpacity: number;
  liveLedGlow: number;
  liveCheekBlush: number;
  liveSparkleBoost: number;
  needsDeform: boolean;
  bufferDirty: boolean;
  lastMetaOpacity: number;
}

interface CachedRigEntry {
  key: string;
  manifest: RigManifest;
  renderConfig: CharacterRenderConfig;
  parts: LoadedPart[];
  partMap: Map<string, LoadedPart>;
  primaryBangsParts: LoadedPart[];
  lastBangsPartId: string | null;
  lashThroughParts: LoadedPart[];
  browParts: LoadedPart[];
  anchors: UnifiedRigAnchors;
}

const MAX_RIG_CACHE = 3;

const VERT_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;

uniform vec2 u_canvasSize;
uniform vec2 u_viewportSize;
uniform float u_zoom;
uniform vec2 u_pan;
uniform vec2 u_offsetPx;

out vec2 v_uv;

void main() {
  v_uv = a_uv;
  float modelAspect = u_canvasSize.x / u_canvasSize.y;
  float viewAspect = u_viewportSize.x / u_viewportSize.y;

  float scaleX = 1.0;
  float scaleY = 1.0;
  if (viewAspect > modelAspect) {
    scaleX = modelAspect / viewAspect;
  } else {
    scaleY = viewAspect / modelAspect;
  }

  vec2 norm = ((a_pos + u_offsetPx) / u_canvasSize) * 2.0 - 1.0;
  norm.y = -norm.y;

  vec2 fitted = vec2(norm.x * scaleX, norm.y * scaleY) * u_zoom + u_pan;
  gl_Position = vec4(fitted, 0.0, 1.0);
}
`;

// Textures are uploaded with UNPACK_PREMULTIPLY_ALPHA_WEBGL = true so bilinear/mipmap
// sampling across transparent (0,0,0,0) borders produces zero dark-fringe halos.
const FRAG_SRC = `#version 300 es
precision highp float;
in vec2 v_uv;

uniform sampler2D u_tex;
uniform float u_opacity;
uniform float u_alphaCutoff;
uniform float u_ledGlow;
uniform float u_cheekBlush;
uniform float u_sparkleBoost;
uniform int u_mode; // 0 = normal, 1 = wireframe, 2 = stencil-mask, 3 = cast-shadow

out vec4 outColor;

void main() {
  if (u_mode == 1) {
    outColor = vec4(0.32, 0.78, 1.0, 0.44);
    return;
  }

  vec4 c = texture(u_tex, v_uv);
  if (u_mode == 2) {
    if (c.a < u_alphaCutoff) discard;
    outColor = vec4(1.0);
    return;
  }

  if (c.a <= 0.002) discard;

  // Dynamic anime bangs cast shadow (soft cool-violet skin tint)
  if (u_mode == 3) {
    float sa = c.a * u_opacity;
    vec3 shadowCol = vec3(0.24, 0.19, 0.42);
    outColor = vec4(shadowCol * sa, sa);
    return;
  }

  if (u_ledGlow > 0.001 || u_sparkleBoost > 0.001 || u_cheekBlush > 0.001) {
    vec3 rgb = clamp(c.rgb / c.a, 0.0, 1.0);

    // Cybernetic cat-ear cyan/neon-lime LED emissive glow
    if (u_ledGlow > 0.001) {
      float cyanMask = smoothstep(0.34, 0.85, rgb.b) * smoothstep(0.24, 0.75, rgb.g);
      float limeMask = smoothstep(0.42, 0.85, rgb.g) * (1.0 - smoothstep(0.35, 0.75, rgb.r * 0.5));
      rgb += vec3(0.08, 0.30, 0.45) * cyanMask * u_ledGlow * 0.7;
      rgb += vec3(0.20, 0.46, 0.09) * limeMask * u_ledGlow * 0.7;
      rgb = min(rgb, vec3(1.0));
    }

    // Glossy Eye Jelly, Iris Glow & LangCore Starry specular boost
    if (u_sparkleBoost > 0.001) {
      rgb = min(vec3(1.0), rgb * (1.0 + u_sparkleBoost * 0.32));
    }

    // Dynamic rosy cheek blush on earless face_base
    if (u_cheekBlush > 0.001) {
      vec2 leftCheek = vec2(0.23, 0.69);
      vec2 rightCheek = vec2(0.77, 0.69);
      float dL = length((v_uv - leftCheek) * vec2(1.0, 1.55));
      float dR = length((v_uv - rightCheek) * vec2(1.0, 1.55));
      float blush = (smoothstep(0.24, 0.02, dL) + smoothstep(0.24, 0.02, dR)) * u_cheekBlush * 0.38;
      rgb = mix(rgb, vec3(1.0, 0.44, 0.54), clamp(blush, 0.0, 0.48));
    }

    c.rgb = rgb * c.a;
  }

  outColor = vec4(c.rgb * u_opacity, c.a * u_opacity);
}
`;

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const sh = gl.createShader(type);
  if (!sh) throw new Error('Failed to create shader');
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh);
    gl.deleteShader(sh);
    throw new Error(`Shader compile error: ${log}`);
  }
  return sh;
}

function createProgram(gl: WebGL2RenderingContext): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
  const prog = gl.createProgram();
  if (!prog) throw new Error('Failed to create program');
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(`Program link error: ${gl.getProgramInfoLog(prog)}`);
  }
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  return prog;
}

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (typeof img.decode === 'function') {
        img.decode().then(() => resolve(img), () => resolve(img));
      } else {
        resolve(img);
      }
    };
    img.onerror = (e) => reject(new Error(`Failed to load ${url}: ${String(e)}`));
    img.src = url;
  });
}

function hashIdToPhase(id: string): number {
  // Strip _upper / _lower suffix so paired hair strand segments share one seamless column phase
  const key = id.replace(/_(upper|lower)$/, '');
  let h = 2166136261;
  for (let i = 0; i < key.length; i++) {
    h ^= key.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return ((h >>> 0) % 1000) / 500 - 1; // [-1, 1)
}

function detectSideSign(id: string): number {
  if (/(?:^|_)L(?:_|\d|$)/.test(id)) return 1;
  if (/(?:^|_)R(?:_|\d|$)/.test(id)) return -1;
  return 0;
}

function classifyPartRole(meta: Live2DPartMeta): {
  role: PartRole;
  sideSign: number;
  isExactId: boolean;
} {
  const id = meta.id;
  let sideSign = detectSideSign(id);

  // 0. Declarative interactive props (prop_*)
  if (id.startsWith('prop_')) {
    if (id.includes('glasses') || id.includes('face')) {
      return { role: PartRole.PROP_FACE, sideSign: 0, isExactId: true };
    }
    if (id.includes('hat') || id.includes('helmet') || id.includes('ribbon') || id.includes('headband')) {
      return { role: PartRole.PROP_HEAD, sideSign: 0, isExactId: true };
    }
    if (id.includes('pose')) {
      return { role: PartRole.PROP_POSE_ARM, sideSign, isExactId: false };
    }
    if (id.includes('rice') || id.includes('basin') || id.includes('hand')) {
      return { role: PartRole.PROP_HAND, sideSign, isExactId: false };
    }
    return { role: PartRole.PROP_FLOAT, sideSign, isExactId: false };
  }

  // 1. Eyes (exact + prefix sub-parts including eye_L/R_iris_glow)
  if (id.startsWith('eye_L_') || id.startsWith('eye_R_')) {
    sideSign = id.startsWith('eye_L_') ? 1 : -1;
    if (id.startsWith('eye_L_closed') || id.startsWith('eye_R_closed')) {
      return { role: PartRole.EYE_CLOSED, sideSign, isExactId: id === 'eye_L_closed' || id === 'eye_R_closed' };
    }
    if (id.startsWith('eye_L_sclera') || id.startsWith('eye_R_sclera')) {
      return { role: PartRole.EYE_SCLERA, sideSign, isExactId: id === 'eye_L_sclera' || id === 'eye_R_sclera' };
    }
    if (id.startsWith('eye_L_iris') || id.startsWith('eye_R_iris')) {
      return { role: PartRole.EYE_IRIS, sideSign, isExactId: id === 'eye_L_iris' || id === 'eye_R_iris' };
    }
    if (id.startsWith('eye_L_highlight_main') || id.startsWith('eye_R_highlight_main')) {
      return { role: PartRole.EYE_HIGHLIGHT_MAIN, sideSign, isExactId: id === 'eye_L_highlight_main' || id === 'eye_R_highlight_main' };
    }
    if (id.startsWith('eye_L_highlight_sub') || id.startsWith('eye_R_highlight_sub')) {
      return { role: PartRole.EYE_HIGHLIGHT_SUB, sideSign, isExactId: id === 'eye_L_highlight_sub' || id === 'eye_R_highlight_sub' };
    }
    if (id.startsWith('eye_L_starry') || id.startsWith('eye_R_starry')) {
      return { role: PartRole.EYE_STARRY, sideSign, isExactId: id === 'eye_L_starry' || id === 'eye_R_starry' };
    }
    if (id.startsWith('eye_L_lashes_upper') || id.startsWith('eye_R_lashes_upper')) {
      return { role: PartRole.EYE_LASHES_UPPER, sideSign, isExactId: id === 'eye_L_lashes_upper' || id === 'eye_R_lashes_upper' };
    }
    if (id.startsWith('eye_L_lashes_lower') || id.startsWith('eye_R_lashes_lower')) {
      return { role: PartRole.EYE_LASHES_LOWER, sideSign, isExactId: id === 'eye_L_lashes_lower' || id === 'eye_R_lashes_lower' };
    }
    if (id.startsWith('eye_L_crease') || id.startsWith('eye_R_crease')) {
      return { role: PartRole.EYE_CREASE, sideSign, isExactId: id === 'eye_L_crease' || id === 'eye_R_crease' };
    }
    return { role: PartRole.EYE_GENERIC, sideSign, isExactId: false };
  }

  // 2. Mouth (mouth_corner_shadow crossfades cleanly with mouth_closed!)
  if (id.startsWith('mouth_')) {
    if (id.startsWith('mouth_closed') || id.startsWith('mouth_corner_shadow')) {
      return { role: PartRole.MOUTH_CLOSED, sideSign: 0, isExactId: id === 'mouth_closed' };
    }
    if (id.startsWith('mouth_pout')) return { role: PartRole.MOUTH_POUT, sideSign: 0, isExactId: id === 'mouth_pout' };
    if (id.startsWith('mouth_cavity') || id.startsWith('mouth_lip_open')) {
      return { role: PartRole.MOUTH_CAVITY, sideSign: 0, isExactId: id === 'mouth_cavity' || id === 'mouth_lip_open' };
    }
    if (id.startsWith('mouth_teeth')) return { role: PartRole.MOUTH_TEETH, sideSign: 0, isExactId: id === 'mouth_teeth' };
    if (id.startsWith('mouth_tongue')) return { role: PartRole.MOUTH_TONGUE, sideSign: 0, isExactId: id === 'mouth_tongue' };
    return { role: PartRole.MOUTH_GENERIC, sideSign: 0, isExactId: false };
  }

  // 3. Brows, Nose, Ears, Face, Blush
  if (id.startsWith('brow_L')) {
    return { role: PartRole.BROW, sideSign: 1, isExactId: id === 'brow_L' };
  }
  if (id.startsWith('brow_R')) {
    return { role: PartRole.BROW, sideSign: -1, isExactId: id === 'brow_R' };
  }
  if (id.startsWith('nose')) {
    return { role: PartRole.NOSE, sideSign: 0, isExactId: id === 'nose' };
  }
  if (id.startsWith('ear_L') || id.startsWith('ear_R')) {
    sideSign = id.startsWith('ear_L') ? 1 : -1;
    return { role: PartRole.EAR, sideSign, isExactId: id === 'ear_L' || id === 'ear_R' };
  }
  if (id === 'face_base') {
    return { role: PartRole.FACE_BASE, sideSign: 0, isExactId: true };
  }
  if (id.startsWith('face_')) {
    return { role: PartRole.FACE_EXTRA, sideSign, isExactId: false };
  }
  if (id.startsWith('blush')) {
    return { role: PartRole.BLUSH, sideSign, isExactId: id === 'blush' };
  }

  // 4. Head Accessories, Cyber Cat Ears & Dafeiyu Head Fins
  if (id.startsWith('cat_ear_L') || id.startsWith('cat_ear_R')) {
    sideSign = id.startsWith('cat_ear_L') ? 1 : -1;
    return { role: PartRole.CAT_EAR, sideSign, isExactId: id === 'cat_ear_L' || id === 'cat_ear_R' };
  }
  if (id.startsWith('head_fin_L') || id.startsWith('head_fin_R') || id.startsWith('fin_L') || id.startsWith('fin_R')) {
    sideSign = id.includes('_L') ? 1 : -1;
    return { role: PartRole.HEAD_FIN, sideSign, isExactId: id === 'head_fin_L' || id === 'head_fin_R' };
  }
  if (id.startsWith('maid_headdress') || id.startsWith('headdress_') || id.startsWith('bow_head_')) {
    return { role: PartRole.MAID_HEADDRESS, sideSign, isExactId: id === 'maid_headdress' || id === 'maid_headdress_base' };
  }
  if (id.startsWith('butterfly_L') || id.startsWith('butterfly_R')) {
    sideSign = id.startsWith('butterfly_L') ? 1 : -1;
    return { role: PartRole.BUTTERFLY, sideSign, isExactId: id === 'butterfly_L' || id === 'butterfly_R' };
  }

  // 5. Hair Strands
  if (id === 'back_hair') {
    return { role: PartRole.BACK_HAIR_WARP, sideSign: 0, isExactId: true };
  }
  if (id.startsWith('hair_back_') || id.startsWith('back_hair_')) {
    return { role: PartRole.HAIR_BACK_STRAND, sideSign, isExactId: id === 'hair_back_core' || id === 'hair_back_sheen' };
  }
  if (id.startsWith('twintail_L') || id.startsWith('twintail_R')) {
    sideSign = id.startsWith('twintail_L') ? 1 : -1;
    return { role: PartRole.TWINTAIL, sideSign, isExactId: id === 'twintail_L' || id === 'twintail_R' };
  }
  if (id.startsWith('hair_side_L') || id.startsWith('hair_side_R')) {
    sideSign = id.startsWith('hair_side_L') ? 1 : -1;
    return { role: PartRole.HAIR_SIDE, sideSign, isExactId: id === 'hair_side_L' || id === 'hair_side_R' };
  }
  if (id.startsWith('hair_bangs')) {
    return { role: PartRole.HAIR_BANGS, sideSign, isExactId: id === 'hair_bangs' };
  }
  if (id.startsWith('ahoge')) {
    return { role: PartRole.AHOGE, sideSign, isExactId: id === 'ahoge' };
  }

  // 6. 5-Segment + Glow Whale Tail
  if (id.startsWith('whale_tail')) {
    return { role: PartRole.WHALE_TAIL, sideSign, isExactId: id === 'whale_tail' || id === 'whale_tail_base' };
  }

  // 7. Body, Arms, Skirts, Apron, Lace, Ribbons, Legs, Bodice, Collar
  if (id === 'body_inner') {
    return { role: PartRole.BODY_INNER, sideSign: 0, isExactId: true };
  }
  if (id.startsWith('neck_shadow')) {
    return { role: PartRole.NECK_SHADOW, sideSign: 0, isExactId: id === 'neck_shadow' };
  }
  if (id.startsWith('body_')) {
    return { role: PartRole.BODY_GENERIC, sideSign, isExactId: false };
  }
  if (id.startsWith('jacket_torso')) {
    return { role: PartRole.JACKET_TORSO, sideSign, isExactId: id === 'jacket_torso' };
  }
  if (id === 'skirt_pleated') {
    return { role: PartRole.SKIRT_PLEATED, sideSign: 0, isExactId: true };
  }
  if (id.startsWith('skirt_') || id.startsWith('apron_') || id.startsWith('lace_')) {
    return { role: PartRole.CLOTH_SWAY, sideSign, isExactId: false };
  }
  if (id.startsWith('strap_')) {
    return { role: PartRole.STRAP, sideSign: sideSign || (id.includes('_L') ? 1 : -1), isExactId: id === 'strap_L' || id === 'strap_R' };
  }
  if (id.startsWith('hip_pouch_')) {
    return { role: PartRole.HIP_POUCH, sideSign, isExactId: id === 'hip_pouch_ribbon_L' };
  }
  if (id.startsWith('waist_ribbon') || id.startsWith('bow_waist_')) {
    return { role: PartRole.WAIST_RIBBON, sideSign, isExactId: id === 'waist_ribbon' };
  }
  if (id.startsWith('ribbon_')) {
    return { role: PartRole.RIBBON, sideSign, isExactId: id === 'ribbon_R' };
  }
  if (
    id.startsWith('arm_L') ||
    id.startsWith('arm_R') ||
    id.startsWith('sleeve_') ||
    id.startsWith('hand_')
  ) {
    if (sideSign === 0) {
      sideSign = id.includes('left') ? 1 : id.includes('right') ? -1 : 1;
    }
    return { role: PartRole.ARM_LIMB, sideSign, isExactId: id === 'arm_L' || id === 'arm_R' };
  }
  if (id.startsWith('leg_') || id.startsWith('shoe_')) {
    return { role: PartRole.LOWER_BODY, sideSign, isExactId: false };
  }
  if (
    id.startsWith('bodice_') ||
    id.startsWith('collar_') ||
    id.startsWith('brooch') ||
    id.startsWith('badge_') ||
    id.startsWith('shoulder_lace_')
  ) {
    return { role: PartRole.CHEST_ACCESSORY, sideSign, isExactId: false };
  }

  // 8. Group Fallback
  if (meta.group === 'head' || meta.group === 'face' || meta.group === 'hair') {
    return { role: PartRole.FALLBACK_HEAD, sideSign, isExactId: false };
  }
  return { role: PartRole.FALLBACK_BODY, sideSign, isExactId: false };
}

function computeUnifiedAnchors(
  manifest: RigManifest,
  parts: LoadedPart[],
  partMap: Map<string, LoadedPart>
): UnifiedRigAnchors {
  const W = manifest.canvasWidth;
  const H = manifest.canvasHeight;

  const headBase0X = manifest.headPivot[0];
  const headBase0Y = manifest.headPivot[1];
  const neckBase0X = manifest.neckPivot[0];
  const neckBase0Y = manifest.neckPivot[1];

  // Unified Whale Tail Spine across all whale_tail* segments (0.00px seam!)
  const tailParts = parts.filter((p) => p.role === PartRole.WHALE_TAIL);
  let tailSpine: TailSpineMetrics = {
    rootX: W * 0.5,
    rootY: H * 0.7,
    dirX: 0,
    dirY: 1,
    perpX: -1,
    perpY: 0,
    maxProj: 1,
  };
  if (tailParts.length > 0) {
    const rootPart =
      partMap.get('whale_tail') ??
      partMap.get('whale_tail_base') ??
      tailParts[0];
    const rX = rootPart.rootX;
    const rY = rootPart.rootY;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const tp of tailParts) {
      const b = tp.meta.bounds;
      if (b.x < minX) minX = b.x;
      if (b.y < minY) minY = b.y;
      if (b.x + b.w > maxX) maxX = b.x + b.w;
      if (b.y + b.h > maxY) maxY = b.y + b.h;
    }
    const spX = (minX + maxX) * 0.5 - rX;
    const spY = (minY + maxY) * 0.5 - rY;
    const spLen = Math.hypot(spX, spY);
    const dirX = spLen >= 4 ? spX / spLen : 0;
    const dirY = spLen >= 4 ? spY / spLen : 1;
    const perpX = -dirY;
    const perpY = dirX;
    let maxProj = 24;
    const cX0 = (minX - rX) * dirX + (minY - rY) * dirY;
    const cX1 = (maxX - rX) * dirX + (minY - rY) * dirY;
    const cX2 = (minX - rX) * dirX + (maxY - rY) * dirY;
    const cX3 = (maxX - rX) * dirX + (maxY - rY) * dirY;
    if (cX0 > maxProj) maxProj = cX0;
    if (cX1 > maxProj) maxProj = cX1;
    if (cX2 > maxProj) maxProj = cX2;
    if (cX3 > maxProj) maxProj = cX3;
    tailSpine = { rootX: rX, rootY: rY, dirX, dirY, perpX, perpY, maxProj };
  }

  const skirtPart = partMap.get('skirt_pleated');
  const backHairCore = partMap.get('hair_back_core') ?? partMap.get('back_hair');
  const bangsMain = partMap.get('hair_bangs');
  const sideHairL = partMap.get('hair_side_L');
  const sideHairR = partMap.get('hair_side_R');
  const armL = partMap.get('arm_L');
  const armR = partMap.get('arm_R');
  const finL = partMap.get('head_fin_L');
  const finR = partMap.get('head_fin_R');
  const headdressBase = partMap.get('maid_headdress_base') ?? partMap.get('maid_headdress');
  const scleraL = partMap.get('eye_L_sclera');
  const scleraR = partMap.get('eye_R_sclera');

  return {
    headBase0X,
    headBase0Y,
    neckBase0X,
    neckBase0Y,
    tailSpine,
    hasSkirtBounds: Boolean(skirtPart),
    skirtX: skirtPart ? skirtPart.meta.bounds.x : 0,
    skirtY: skirtPart ? skirtPart.meta.bounds.y : 0,
    skirtW: skirtPart ? Math.max(1, skirtPart.meta.bounds.w) : 1,
    skirtH: skirtPart ? Math.max(1, skirtPart.meta.bounds.h) : 1,
    hasBackHairBounds: Boolean(backHairCore),
    backHairTopY: backHairCore ? backHairCore.meta.bounds.y : 0,
    backHairH: backHairCore ? Math.max(1, backHairCore.meta.bounds.h) : 1,
    hasBangsBounds: Boolean(bangsMain),
    bangsTopY: bangsMain ? bangsMain.meta.bounds.y : 0,
    bangsH: bangsMain ? Math.max(1, bangsMain.meta.bounds.h) : 1,
    hasSideHairL: Boolean(sideHairL),
    sideHairLRootX: sideHairL ? sideHairL.rootX : 0,
    sideHairLRootY: sideHairL ? sideHairL.rootY : 0,
    sideHairLTopY: sideHairL ? sideHairL.meta.bounds.y : 0,
    sideHairLH: sideHairL ? Math.max(1, sideHairL.meta.bounds.h) : 1,
    hasSideHairR: Boolean(sideHairR),
    sideHairRRootX: sideHairR ? sideHairR.rootX : 0,
    sideHairRRootY: sideHairR ? sideHairR.rootY : 0,
    sideHairRTopY: sideHairR ? sideHairR.meta.bounds.y : 0,
    sideHairRH: sideHairR ? Math.max(1, sideHairR.meta.bounds.h) : 1,
    hasArmL: Boolean(armL),
    armLRootX: armL ? armL.rootX : 0,
    armLRootY: armL ? armL.rootY : 0,
    armLTopY: armL ? armL.meta.bounds.y : 0,
    armLH: armL ? Math.max(1, armL.meta.bounds.h) : 1,
    hasArmR: Boolean(armR),
    armRRootX: armR ? armR.rootX : 0,
    armRRootY: armR ? armR.rootY : 0,
    armRTopY: armR ? armR.meta.bounds.y : 0,
    armRH: armR ? Math.max(1, armR.meta.bounds.h) : 1,
    hasHeadFinL: Boolean(finL),
    headFinLRootX: finL ? finL.rootX : 0,
    headFinLRootY: finL ? finL.rootY : 0,
    hasHeadFinR: Boolean(finR),
    headFinRRootX: finR ? finR.rootX : 0,
    headFinRRootY: finR ? finR.rootY : 0,
    hasHeaddressBase: Boolean(headdressBase),
    headdressRootX: headdressBase ? headdressBase.rootX : 0,
    headdressRootY: headdressBase ? headdressBase.rootY : 0,
    eyeLScleraH: scleraL ? Math.max(12, scleraL.meta.bounds.h) : 28,
    eyeRScleraH: scleraR ? Math.max(12, scleraR.meta.bounds.h) : 28,
  };
}

export class Live2DWebGLRenderer {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext;
  private program: WebGLProgram;
  private manifest: RigManifest | null = null;
  private renderConfig: CharacterRenderConfig = DEFAULT_RENDER_CONFIG;
  private parts: LoadedPart[] = [];
  private partMap = new Map<string, LoadedPart>();
  private primaryBangsParts: LoadedPart[] = [];
  private lastBangsPartId: string | null = null;
  private lashThroughParts: LoadedPart[] = [];
  private browParts: LoadedPart[] = [];
  private anchors: UnifiedRigAnchors | null = null;
  private rigCache: CachedRigEntry[] = [];
  private disposed = false;
  private contextLost = false;
  private hasVisibleAnimatedProp = false;
  private onContextRestoredCallback: (() => void) | null = null;
  private loadVersion = 0;

  // Preallocated Zero-GC scratch buffers
  private faceWarpDx = new Float32Array(16);
  private faceWarpDy = new Float32Array(16);
  private backHairWarpDx = new Float32Array(16);
  private backHairWarpDy = new Float32Array(16);
  private skirtWarpDx = new Float32Array(16);
  private skirtWarpDy = new Float32Array(16);
  private warpOut = new Float32Array(2);
  private tmpX = 0;
  private tmpY = 0;
  private lastParams = new Float32Array(PARAM_KEYS.length);
  private lastParamsValid = false;
  private hitPixel = new Uint8Array(4);

  // Hoisted frame-constant kinematics (computed ONCE per frame — zero closures!)
  private fAx = 0;
  private fAy = 0;
  private fAzRad = 0;
  private fBx = 0;
  private fBy = 0;
  private fBzRad = 0;
  private fBreath = 0;
  private fBodyPivotX = 0;
  private fBodyPivotY = 0;
  private fNeckBase0X = 0;
  private fNeckBase0Y = 0;
  private fNeckCollarY = 0;
  private fNeckSpan = 24;
  private fHeadBase0X = 0;
  private fHeadBase0Y = 0;
  private fUpperSpan = 1;
  private fLiveNeckBaseX = 0;
  private fLiveNeckBaseY = 0;
  private fLiveBodyRollAtNeck = 0;
  private fNeckRoll = 0;
  private fNeckFollowX = 0;
  private fLiveHeadPivotX = 0;
  private fLiveHeadPivotY = 0;
  private fCosHeadRoll = 1;
  private fSinHeadRoll = 0;
  private fOpenL = 1;
  private fOpenR = 1;
  private fSmileL = 0;
  private fSmileR = 0;
  private fStarry = 0;
  private fMouthOpen = 0;
  private fMouthForm = 0;
  private fMouthFunnel = 0;
  private fMouthPucker = 0;
  private fMouthX = 0;
  private fCheekPuff = 0;
  private fClosedFactorL = 0;
  private fClosedFactorR = 0;
  private fPoutBlend = 0;
  private fOpenAlpha = 0;
  private fMouthScaleX = 1;
  private fMouthScaleY = 1;
  private fMouthShiftX = 0;
  private fTailTravelActive = false;
  private fTimeSec = 0;

  // Uniform locations
  private uCanvasSize: WebGLUniformLocation | null = null;
  private uViewportSize: WebGLUniformLocation | null = null;
  private uZoom: WebGLUniformLocation | null = null;
  private uPan: WebGLUniformLocation | null = null;
  private uOffsetPx: WebGLUniformLocation | null = null;
  private uTex: WebGLUniformLocation | null = null;
  private uOpacity: WebGLUniformLocation | null = null;
  private uAlphaCutoff: WebGLUniformLocation | null = null;
  private uLedGlow: WebGLUniformLocation | null = null;
  private uCheekBlush: WebGLUniformLocation | null = null;
  private uSparkleBoost: WebGLUniformLocation | null = null;
  private uMode: WebGLUniformLocation | null = null;

  // WebGL2 state cache
  private cachedProgram: WebGLProgram | null = null;
  private cachedVao: WebGLVertexArrayObject | null = null;
  private cachedTexUnit = -1;
  private cachedBoundTexture: WebGLTexture | null = null;
  private cachedArrayBuffer: WebGLBuffer | null = null;
  private cachedBlendEnabled: boolean | null = null;
  private cachedBlendSrc = -1;
  private cachedBlendDst = -1;
  private cachedStencilTest: boolean | null = null;
  private cachedColorMask: boolean | null = null;
  private cachedTexUniformBound = false;
  private cachedMode = -1;
  private cachedOpacity = NaN;
  private cachedAlphaCutoff = NaN;
  private cachedLedGlow = NaN;
  private cachedCheekBlush = NaN;
  private cachedSparkleBoost = NaN;
  private cachedOffsetX = NaN;
  private cachedOffsetY = NaN;
  private cachedCanvasW = NaN;
  private cachedCanvasH = NaN;
  private cachedViewportW = NaN;
  private cachedViewportH = NaN;
  private cachedZoom = NaN;
  private cachedPanX = NaN;
  private cachedPanY = NaN;

  private readonly handleContextLost = (e: Event): void => {
    e.preventDefault();
    this.contextLost = true;
    this.loadVersion++;
    this.rigCache = [];
    this.parts = [];
    this.partMap.clear();
    this.primaryBangsParts = [];
    this.lastBangsPartId = null;
    this.lashThroughParts = [];
    this.browParts = [];
    this.anchors = null;
    this.resetGlStateCache();
  };

  private readonly handleContextRestored = (): void => {
    if (this.disposed) return;
    this.contextLost = false;
    this.initProgramAndUniforms();
    this.onContextRestoredCallback?.();
  };

  constructor(canvas: HTMLCanvasElement, options?: { onContextRestored?: () => void }) {
    this.canvas = canvas;
    this.onContextRestoredCallback = options?.onContextRestored ?? null;
    const gl = canvas.getContext('webgl2', {
      alpha: true,
      antialias: true,
      premultipliedAlpha: true,
      stencil: true,
      preserveDrawingBuffer: true,
    });
    if (!gl) throw new Error('WebGL2 is not supported in this browser.');
    this.gl = gl;
    this.program = createProgram(gl);
    this.bindUniformLocations();
    this.resetGlStateCache();

    canvas.addEventListener('webglcontextlost', this.handleContextLost);
    canvas.addEventListener('webglcontextrestored', this.handleContextRestored);
  }

  private initProgramAndUniforms(): void {
    this.program = createProgram(this.gl);
    this.bindUniformLocations();
    this.resetGlStateCache();
  }

  private bindUniformLocations(): void {
    const gl = this.gl;
    this.uCanvasSize = gl.getUniformLocation(this.program, 'u_canvasSize');
    this.uViewportSize = gl.getUniformLocation(this.program, 'u_viewportSize');
    this.uZoom = gl.getUniformLocation(this.program, 'u_zoom');
    this.uPan = gl.getUniformLocation(this.program, 'u_pan');
    this.uOffsetPx = gl.getUniformLocation(this.program, 'u_offsetPx');
    this.uTex = gl.getUniformLocation(this.program, 'u_tex');
    this.uOpacity = gl.getUniformLocation(this.program, 'u_opacity');
    this.uAlphaCutoff = gl.getUniformLocation(this.program, 'u_alphaCutoff');
    this.uLedGlow = gl.getUniformLocation(this.program, 'u_ledGlow');
    this.uCheekBlush = gl.getUniformLocation(this.program, 'u_cheekBlush');
    this.uSparkleBoost = gl.getUniformLocation(this.program, 'u_sparkleBoost');
    this.uMode = gl.getUniformLocation(this.program, 'u_mode');
  }

  private resetGlStateCache(): void {
    this.cachedProgram = null;
    this.cachedVao = null;
    this.cachedTexUnit = -1;
    this.cachedBoundTexture = null;
    this.cachedArrayBuffer = null;
    this.cachedBlendEnabled = null;
    this.cachedBlendSrc = -1;
    this.cachedBlendDst = -1;
    this.cachedStencilTest = null;
    this.cachedColorMask = null;
    this.cachedTexUniformBound = false;
    this.cachedMode = -1;
    this.cachedOpacity = NaN;
    this.cachedAlphaCutoff = NaN;
    this.cachedLedGlow = NaN;
    this.cachedCheekBlush = NaN;
    this.cachedSparkleBoost = NaN;
    this.cachedOffsetX = NaN;
    this.cachedOffsetY = NaN;
    this.cachedCanvasW = NaN;
    this.cachedCanvasH = NaN;
    this.cachedViewportW = NaN;
    this.cachedViewportH = NaN;
    this.cachedZoom = NaN;
    this.cachedPanX = NaN;
    this.cachedPanY = NaN;
  }

  private getRigCacheKey(manifest: RigManifest): string {
    return `${manifest.packId}::${manifest.contentHash}`;
  }

  private releaseParts(parts: LoadedPart[]): void {
    const gl = this.gl;
    gl.bindVertexArray(null);
    for (const old of parts) {
      gl.deleteVertexArray(old.vao);
      gl.deleteVertexArray(old.wireVao);
      gl.deleteTexture(old.texture);
      gl.deleteBuffer(old.vertexBuffer);
      gl.deleteBuffer(old.uvBuffer);
      gl.deleteBuffer(old.indexBuffer);
      gl.deleteBuffer(old.wireIndexBuffer);
    }
  }

  private activateRigEntry(entry: CachedRigEntry, incomingManifest: RigManifest): void {
    const incomingMap = new Map<string, Live2DPartMeta>();
    for (const m of incomingManifest.parts) {
      incomingMap.set(m.id, m);
    }
    for (const p of entry.parts) {
      const m = incomingMap.get(p.meta.id);
      if (m) {
        p.meta.visible = m.visible;
        p.meta.opacity = m.opacity;
      }
      p.needsDeform = true;
      p.bufferDirty = true;
    }
    this.manifest = incomingManifest;
    this.renderConfig = entry.renderConfig;
    this.parts = entry.parts;
    this.partMap = entry.partMap;
    this.primaryBangsParts = entry.primaryBangsParts;
    this.lastBangsPartId = entry.lastBangsPartId;
    this.lashThroughParts = entry.lashThroughParts;
    this.browParts = entry.browParts;
    this.anchors = entry.anchors;
    this.hasVisibleAnimatedProp = entry.parts.some(
      (p) =>
        p.meta.visible &&
        (p.role === PartRole.PROP_FLOAT ||
          p.role === PartRole.PROP_HAND ||
          p.role === PartRole.PROP_POSE_ARM)
    );
    this.lastParamsValid = false;
    this.resetGlStateCache();
  }

  public async loadRig(
    manifest: RigManifest,
    renderConfig: CharacterRenderConfig = DEFAULT_RENDER_CONFIG
  ): Promise<void> {
    if (this.contextLost) return;
    const gl = this.gl;
    const version = ++this.loadVersion;
    const cacheKey = this.getRigCacheKey(manifest);

    // 0ms zero-latency hot-swap when switching back to a recently cached character
    const cachedIdx = this.rigCache.findIndex((c) => c.key === cacheKey);
    if (cachedIdx >= 0) {
      const [entry] = this.rigCache.splice(cachedIdx, 1);
      entry.renderConfig = renderConfig;
      this.rigCache.unshift(entry);
      this.activateRigEntry(entry, manifest);
      return;
    }

    const sorted = [...manifest.parts].sort((a, b) => a.zIndex - b.zIndex);
    const images = await Promise.all(sorted.map((p) => loadImage(p.src)));
    if (this.disposed || this.contextLost || version !== this.loadVersion) return;

    const recheckIdx = this.rigCache.findIndex((c) => c.key === cacheKey);
    if (recheckIdx >= 0) {
      const [entry] = this.rigCache.splice(recheckIdx, 1);
      entry.renderConfig = renderConfig;
      this.rigCache.unshift(entry);
      this.activateRigEntry(entry, manifest);
      return;
    }

    const newParts: LoadedPart[] = [];
    const newPartMap = new Map<string, LoadedPart>();

    try {
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      for (let i = 0; i < sorted.length; i++) {
        const meta = sorted[i];
        const img = images[i];

        const tex = gl.createTexture()!;
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        gl.generateMipmap(gl.TEXTURE_2D);

        const cols = Math.max(2, meta.meshCols);
        const rows = Math.max(2, meta.meshRows);
        const vertCount = (cols + 1) * (rows + 1);
        const basePositions = new Float32Array(vertCount * 2);
        const deformedPositions = new Float32Array(vertCount * 2);
        const uvs = new Float32Array(vertCount * 2);

        let vi = 0;
        for (let r = 0; r <= rows; r++) {
          const v = r / rows;
          const py = meta.bounds.y + v * meta.bounds.h;
          for (let c = 0; c <= cols; c++) {
            const u = c / cols;
            const px = meta.bounds.x + u * meta.bounds.w;
            basePositions[vi] = px;
            basePositions[vi + 1] = py;
            deformedPositions[vi] = px;
            deformedPositions[vi + 1] = py;
            uvs[vi] = u;
            uvs[vi + 1] = v;
            vi += 2;
          }
        }

        const indices = new Uint16Array(rows * cols * 6);
        const wireIndices = new Uint16Array(rows * cols * 10);
        let ii = 0;
        let wi = 0;
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const tl = r * (cols + 1) + c;
            const tr = tl + 1;
            const bl = tl + (cols + 1);
            const br = bl + 1;
            indices[ii++] = tl;
            indices[ii++] = bl;
            indices[ii++] = tr;
            indices[ii++] = tr;
            indices[ii++] = bl;
            indices[ii++] = br;
            wireIndices[wi++] = tl;
            wireIndices[wi++] = tr;
            wireIndices[wi++] = tr;
            wireIndices[wi++] = br;
            wireIndices[wi++] = br;
            wireIndices[wi++] = bl;
            wireIndices[wi++] = bl;
            wireIndices[wi++] = tl;
            wireIndices[wi++] = tl;
            wireIndices[wi++] = br;
          }
        }

        // CRITICAL: Unbind any active VAO (e.g. previous character's last-drawn part such as ahoge)
        // before binding ELEMENT_ARRAY_BUFFER, otherwise WebGL2 writes the new indexBuffer/wireIndexBuffer
        // directly into the still-bound VAO and corrupts it when switching characters back!
        gl.bindVertexArray(null);
        this.cachedVao = null;

        const vertexBuffer = gl.createBuffer()!;
        gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, deformedPositions, gl.DYNAMIC_DRAW);

        const uvBuffer = gl.createBuffer()!;
        gl.bindBuffer(gl.ARRAY_BUFFER, uvBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, uvs, gl.STATIC_DRAW);

        const indexBuffer = gl.createBuffer()!;
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);

        const wireIndexBuffer = gl.createBuffer()!;
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireIndexBuffer);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, wireIndices, gl.STATIC_DRAW);

        // Pre-bind triangle VAO & wireframe VAO to eliminate per-draw attrib setup overhead
        const vao = gl.createVertexArray()!;
        gl.bindVertexArray(vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, uvBuffer);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);

        const wireVao = gl.createVertexArray()!;
        gl.bindVertexArray(wireVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, uvBuffer);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireIndexBuffer);
        gl.bindVertexArray(null);

        const classified = classifyPartRole(meta);
        const rootX = meta.pivot[0];
        const rootY = meta.pivot[1];
        const loaded: LoadedPart = {
          meta: { ...meta },
          role: classified.role,
          sideSign: classified.sideSign,
          isExactId: classified.isExactId,
          isBowHead: meta.id.startsWith('bow_head_'),
          isNeckSubPart: meta.id.includes('neck'),
          isIrisGlow: meta.id.includes('iris_glow'),
          isTailGlow: meta.id.includes('whale_tail_glow'),
          isSkirtPanel: meta.id.startsWith('skirt_panel_'),
          isSkirtRibbon: meta.id.startsWith('skirt_ribbon_'),
          hashPhase: classified.isExactId ? 0 : hashIdToPhase(meta.id),
          rootX,
          rootY,
          texture: tex,
          vertexBuffer,
          uvBuffer,
          indexBuffer,
          wireIndexBuffer,
          vao,
          wireVao,
          indexCount: indices.length,
          wireIndexCount: wireIndices.length,
          basePositions,
          deformedPositions,
          uvs,
          liveOpacity: meta.opacity,
          liveLedGlow: 0,
          liveCheekBlush: 0,
          liveSparkleBoost: 0,
          needsDeform: true,
          bufferDirty: true,
          lastMetaOpacity: meta.opacity,
        };
        newParts.push(loaded);
        newPartMap.set(meta.id, loaded);
      }
    } catch (err) {
      this.releaseParts(newParts);
      throw err;
    }

    gl.bindVertexArray(null);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);

    // Avoid 4x cast-shadow / over-bangs stacking when both base hair_bangs and sub-strands exist
    const allBangsParts = newParts.filter((p) => p.role === PartRole.HAIR_BANGS);
    const exactBangs = newPartMap.get('hair_bangs');
    const primaryBangsParts = exactBangs ? [exactBangs] : allBangsParts;
    const lastBangsPartId =
      allBangsParts.length > 0 ? allBangsParts[allBangsParts.length - 1].meta.id : null;
    const lashThroughParts = newParts.filter(
      (p) =>
        p.role === PartRole.EYE_LASHES_UPPER ||
        p.role === PartRole.EYE_CREASE ||
        p.role === PartRole.EYE_CLOSED
    );
    const browParts = newParts.filter((p) => p.role === PartRole.BROW);
    const anchors = computeUnifiedAnchors(manifest, newParts, newPartMap);

    const newEntry: CachedRigEntry = {
      key: cacheKey,
      manifest,
      renderConfig,
      parts: newParts,
      partMap: newPartMap,
      primaryBangsParts,
      lastBangsPartId,
      lashThroughParts,
      browParts,
      anchors,
    };

    this.rigCache.unshift(newEntry);
    while (this.rigCache.length > MAX_RIG_CACHE) {
      const evicted = this.rigCache.pop()!;
      this.releaseParts(evicted.parts);
    }

    this.activateRigEntry(newEntry, manifest);
  }

  public updatePartState(partStates: Record<string, { visible: boolean; opacity: number }>): void {
    let anyAnimProp = false;
    for (const p of this.parts) {
      const st = partStates[p.meta.id];
      if (st) {
        if (p.meta.visible !== st.visible) {
          p.meta.visible = st.visible;
          if (st.visible) p.needsDeform = true;
        }
        if (p.meta.opacity !== st.opacity) {
          p.meta.opacity = st.opacity;
          p.needsDeform = true;
        }
      }
      if (
        p.meta.visible &&
        (p.role === PartRole.PROP_FLOAT ||
          p.role === PartRole.PROP_HAND ||
          p.role === PartRole.PROP_POSE_ARM)
      ) {
        anyAnimProp = true;
      }
    }
    this.hasVisibleAnimatedProp = anyAnimProp;
  }

  private shouldDeformFrame(p: ParamValues): boolean {
    const lp = this.lastParams;
    let changed = !this.lastParamsValid;

    if (changed) {
      for (let i = 0; i < PARAM_KEYS.length; i++) {
        lp[i] = p[PARAM_KEYS[i]];
      }
      this.lastParamsValid = true;
    } else {
      const eps = 1e-5;
      for (let i = 0; i < PARAM_KEYS.length; i++) {
        const val = p[PARAM_KEYS[i]];
        if (Math.abs(val - lp[i]) > eps) {
          lp[i] = val;
          changed = true;
        }
      }
    }

    return (
      changed ||
      p.ParamEyeStarry > 0.001 ||
      Math.abs(p.ParamTailSway) > 0.002 ||
      this.hasVisibleAnimatedProp
    );
  }

  private rotate2DInPlace(x: number, y: number, px: number, py: number, rad: number): void {
    const dx = x - px;
    const dy = y - py;
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    this.tmpX = px + dx * c - dy * s;
    this.tmpY = py + dx * s + dy * c;
  }

  private evalBodyPointInPlace(
    xIn: number,
    yIn: number,
    depthParallax: number,
    applyBreathLift: boolean
  ): void {
    const uwRaw = (this.fBodyPivotY - yIn) / this.fUpperSpan;
    const uw = uwRaw < 0 ? 0 : uwRaw > 1.05 ? 1.05 : uwRaw;
    let nx = xIn + this.fBx * 16 * uw * depthParallax;
    const ny =
      yIn -
      this.fBy * 8.5 * uw * depthParallax -
      (applyBreathLift ? this.fBreath * 7.2 * uw : 0);
    nx = this.fBodyPivotX + (nx - this.fBodyPivotX) * (1 - Math.abs(this.fBx) * 0.05 * uw);
    const uwRoll = 0.32 + 0.68 * uw;
    const rollTheta = this.fBzRad * 0.52 * (uwRoll < 1 ? uwRoll : 1);
    this.rotate2DInPlace(nx, ny, this.fBodyPivotX, this.fBodyPivotY, rollTheta);
  }

  private applyHeadTransformInPlace(
    x: number,
    y: number,
    depthParallaxX: number,
    depthParallaxY: number,
    perspScale: number
  ): void {
    let rx = x - this.fHeadBase0X + this.fAx * 14.5 * depthParallaxX;
    let ry = y - this.fHeadBase0Y - this.fAy * 10.5 * depthParallaxY;
    const shrinkX = 1 - Math.abs(this.fAx) * perspScale;
    const rxNorm = rx / 180;
    const symCurveY = -(rxNorm * rxNorm) * this.fAy * 2.2 * depthParallaxX;
    rx *= shrinkX;
    ry += symCurveY;
    this.tmpX = this.fLiveHeadPivotX + rx * this.fCosHeadRoll - ry * this.fSinHeadRoll;
    this.tmpY = this.fLiveHeadPivotY + rx * this.fSinHeadRoll + ry * this.fCosHeadRoll;
  }

  private applyNeckDeformInPlace(xIn: number, yIn: number): void {
    const neckT = Math.max(0, Math.min(1.4, (this.fNeckCollarY - yIn) / this.fNeckSpan));
    if (neckT <= 0.0001) {
      this.evalBodyPointInPlace(xIn, yIn, 1.0, true);
      return;
    }
    const clampedT = neckT < 1 ? neckT : 1;
    const smoothW = clampedT * clampedT * (3 - 2 * clampedT);
    const overTab = neckT > 1 ? neckT - 1 : 0;

    let lx = xIn - this.fNeckBase0X;
    let ly = yIn - this.fNeckBase0Y;
    lx *= 1 - overTab * (0.14 + Math.abs(this.fAx) * 0.16);
    ly *= 1 + this.fAy * 0.14 * clampedT;
    lx += this.fNeckFollowX * smoothW;

    const localBend = this.fNeckRoll * smoothW + this.fAzRad * 0.36 * overTab;
    this.rotate2DInPlace(lx, ly, 0, 0, localBend);
    const bxLocal = this.tmpX;
    const byLocal = this.tmpY;

    this.rotate2DInPlace(bxLocal, byLocal, 0, 0, this.fLiveBodyRollAtNeck);
    this.tmpX += this.fLiveNeckBaseX;
    this.tmpY += this.fLiveNeckBaseY;
  }

  /**
   * Computes all frame-constant FK pivots, expression scalars, and shared 4x4 Bezier warp grids
   * ONCE per frame instead of 117x per frame — zero closures, zero allocations.
   */
  private prepareFrameKinematics(
    p: ParamValues,
    manifest: RigManifest,
    anchors: UnifiedRigAnchors,
    timeSec: number
  ): void {
    const W = manifest.canvasWidth;
    const H = manifest.canvasHeight;

    this.fTimeSec = timeSec;
    this.fAx = p.ParamAngleX / 30;
    this.fAy = p.ParamAngleY / 30;
    this.fAzRad = (p.ParamAngleZ * Math.PI) / 180;
    this.fBx = p.ParamBodyAngleX / 15;
    this.fBy = p.ParamBodyAngleY / 10;
    this.fBzRad = (p.ParamBodyAngleZ * Math.PI) / 180;
    this.fBreath = p.ParamBreath;

    this.fBodyPivotX = W * 0.5;
    this.fBodyPivotY = H * 0.88;
    this.fNeckBase0X = anchors.neckBase0X;
    this.fNeckBase0Y = anchors.neckBase0Y;
    this.fNeckCollarY = anchors.neckBase0Y + 8;
    this.fHeadBase0X = anchors.headBase0X;
    this.fHeadBase0Y = anchors.headBase0Y;
    this.fNeckSpan = Math.max(24, this.fNeckCollarY - this.fHeadBase0Y);
    this.fUpperSpan = Math.max(1, this.fBodyPivotY - this.fHeadBase0Y);

    // 1. Live Neck Base & Body Roll
    this.evalBodyPointInPlace(this.fNeckBase0X, this.fNeckBase0Y, 1.0, true);
    this.fLiveNeckBaseX = this.tmpX;
    this.fLiveNeckBaseY = this.tmpY;
    const neckBaseUWRaw = (this.fBodyPivotY - this.fNeckBase0Y) / this.fUpperSpan;
    const neckBaseUW = neckBaseUWRaw < 0 ? 0 : neckBaseUWRaw > 1.05 ? 1.05 : neckBaseUWRaw;
    const neckRollW = 0.32 + 0.68 * neckBaseUW;
    this.fLiveBodyRollAtNeck = this.fBzRad * 0.52 * (neckRollW < 1 ? neckRollW : 1);

    // 2. Live Head Joint at top of neck (0.00px disconnect!)
    this.fNeckRoll = this.fAzRad * 0.32;
    this.fNeckFollowX = this.fAx * 6.5;
    const neckLenScale = 1 + this.fAy * 0.14;
    const neckVecX = this.fHeadBase0X - this.fNeckBase0X + this.fNeckFollowX;
    const neckVecY = (this.fHeadBase0Y - this.fNeckBase0Y) * neckLenScale;
    this.rotate2DInPlace(
      this.fLiveNeckBaseX + neckVecX,
      this.fLiveNeckBaseY + neckVecY,
      this.fLiveNeckBaseX,
      this.fLiveNeckBaseY,
      this.fLiveBodyRollAtNeck + this.fNeckRoll
    );
    this.fLiveHeadPivotX = this.tmpX;
    this.fLiveHeadPivotY = this.tmpY;
    const totalHeadRoll = this.fLiveBodyRollAtNeck + this.fAzRad * 0.78;
    this.fCosHeadRoll = Math.cos(totalHeadRoll);
    this.fSinHeadRoll = Math.sin(totalHeadRoll);

    // 3. Shared expression scalars
    this.fOpenL = Math.max(0, Math.min(1.25, p.ParamEyeLOpen));
    this.fOpenR = Math.max(0, Math.min(1.25, p.ParamEyeROpen));
    this.fSmileL = Math.max(0, Math.min(1, p.ParamEyeLSmile));
    this.fSmileR = Math.max(0, Math.min(1, p.ParamEyeRSmile));
    this.fStarry = Math.max(0, Math.min(1, p.ParamEyeStarry));
    this.fMouthOpen = Math.max(0, Math.min(1, p.ParamMouthOpenY));
    this.fMouthForm = Math.max(-1, Math.min(1, p.ParamMouthForm));
    this.fMouthFunnel = Math.max(0, Math.min(1, p.ParamMouthFunnel));
    this.fMouthPucker = Math.max(0, Math.min(1, p.ParamMouthPucker));
    this.fMouthX = Math.max(-1, Math.min(1, p.ParamMouthX));
    this.fCheekPuff = Math.max(0, Math.min(1, p.ParamCheekPuff));

    this.fClosedFactorL = Math.max(
      this.fOpenL < 0.32 ? (0.32 - this.fOpenL) / 0.32 : 0,
      this.fSmileL > 0.76 && this.fOpenL < 0.45 ? (this.fSmileL - 0.76) / 0.24 : 0
    );
    this.fClosedFactorR = Math.max(
      this.fOpenR < 0.32 ? (0.32 - this.fOpenR) / 0.32 : 0,
      this.fSmileR > 0.76 && this.fOpenR < 0.45 ? (this.fSmileR - 0.76) / 0.24 : 0
    );

    this.fPoutBlend = Math.max(
      0,
      Math.min(1, Math.max((this.fMouthPucker - 0.30) * 2.2, (this.fMouthFunnel - 0.42) * 2.1))
    );
    this.fOpenAlpha = Math.max(0, Math.min(1, (this.fMouthOpen - 0.06) * 6.5));
    this.fMouthScaleX =
      0.86 + this.fMouthForm * 0.28 - this.fMouthFunnel * 0.32 - this.fMouthPucker * 0.38;
    this.fMouthScaleY =
      0.24 + this.fMouthOpen * 0.92 + this.fMouthFunnel * 0.24 - this.fMouthPucker * 0.16;
    this.fMouthShiftX = this.fMouthX * 7.5;
    this.fTailTravelActive = Math.abs(p.ParamTailSway) > 0.002;

    // 4. Shared 4x4 Bezier Warp Grids (computed once per deformed frame)
    this.faceWarpDx.fill(0);
    this.faceWarpDy.fill(0);
    const puffX = this.fCheekPuff * 12.0;
    const jawDrop = this.fMouthOpen * 5.8;
    const turnCheek = this.fAx * 6.2;
    this.faceWarpDx[8] = -puffX + turnCheek * 0.65;
    this.faceWarpDx[9] = -puffX * 0.3 + turnCheek;
    this.faceWarpDx[10] = puffX * 0.3 + turnCheek;
    this.faceWarpDx[11] = puffX + turnCheek * 0.65;
    this.faceWarpDy[8] = this.fCheekPuff * 2.5;
    this.faceWarpDy[11] = this.fCheekPuff * 2.5;
    this.faceWarpDx[12] = -puffX * 0.4 + turnCheek * 0.22;
    this.faceWarpDx[13] = turnCheek * 0.18;
    this.faceWarpDx[14] = turnCheek * 0.18;
    this.faceWarpDx[15] = puffX * 0.4 + turnCheek * 0.22;
    this.faceWarpDy[13] = jawDrop;
    this.faceWarpDy[14] = jawDrop;

    this.backHairWarpDx.fill(0);
    this.backHairWarpDy.fill(0);
    const s1 = p.ParamHairBack1 * 19;
    const s2 = p.ParamHairBack2 * 36;
    const breathSpread = this.fBreath * 5.2;
    for (let c = 0; c < 4; c++) {
      const side = (c - 1.5) / 1.5;
      this.backHairWarpDx[4 + c] = s1 * 0.5;
      this.backHairWarpDx[8 + c] = s1 * 0.95 + side * breathSpread * 0.5;
      this.backHairWarpDx[12 + c] = s2 + side * breathSpread;
      this.backHairWarpDy[8 + c] = -Math.abs(s1) * 0.14;
      this.backHairWarpDy[12 + c] = -Math.abs(s2) * 0.19;
    }

    this.skirtWarpDx.fill(0);
    this.skirtWarpDy.fill(0);
    const sway1 = p.ParamSkirtSway * 16;
    const sway2 = p.ParamSkirtSway * 34;
    const flare = Math.abs(p.ParamSkirtSway) * 15 + this.fBreath * 4.0;
    for (let c = 0; c < 4; c++) {
      const side = (c - 1.5) / 1.5;
      this.skirtWarpDx[4 + c] = sway1 * 0.45 + side * flare * 0.25;
      this.skirtWarpDx[8 + c] = sway1 * 0.95 + side * flare * 0.65;
      this.skirtWarpDx[12 + c] = sway2 + side * flare;
      this.skirtWarpDy[8 + c] = -Math.abs(sway1) * 0.12 - side * p.ParamSkirtSway * 3.5;
      this.skirtWarpDy[12 + c] = -Math.abs(sway2) * 0.18 - side * p.ParamSkirtSway * 6.0;
    }
  }

  private deformPart(part: LoadedPart, p: ParamValues, anchors: UnifiedRigAnchors): void {
    const role = part.role;
    const base = part.basePositions;
    const dst = part.deformedPositions;
    const uvs = part.uvs;
    const b = part.meta.bounds;

    const ax = this.fAx;
    const ay = this.fAy;
    const azRad = this.fAzRad;
    const bx = this.fBx;
    const bzRad = this.fBzRad;
    const breath = this.fBreath;
    const openL = this.fOpenL;
    const openR = this.fOpenR;
    const smileL = this.fSmileL;
    const smileR = this.fSmileR;
    const starry = this.fStarry;
    const mouthOpen = this.fMouthOpen;
    const mouthForm = this.fMouthForm;
    const mouthFunnel = this.fMouthFunnel;
    const mouthPucker = this.fMouthPucker;
    const mouthX = this.fMouthX;
    const cheekPuff = this.fCheekPuff;
    const timeSec = this.fTimeSec;

    let opacity = part.meta.opacity;
    let ledGlow = 0;
    let cheekBlush = 0;
    let sparkleBoost = 0;

    const isLeftPart = part.sideSign >= 0;
    const eyeClosedF = isLeftPart ? this.fClosedFactorL : this.fClosedFactorR;

    if (role === PartRole.EYE_CLOSED) {
      const closedBase = part.meta.opacity > 0.001 ? part.meta.opacity : 1.0;
      opacity = closedBase * Math.min(1, eyeClosedF);
    } else if (
      role === PartRole.EYE_SCLERA ||
      role === PartRole.EYE_IRIS ||
      role === PartRole.EYE_HIGHLIGHT_MAIN ||
      role === PartRole.EYE_HIGHLIGHT_SUB ||
      role === PartRole.EYE_LASHES_UPPER ||
      role === PartRole.EYE_LASHES_LOWER ||
      role === PartRole.EYE_GENERIC
    ) {
      const eyeOpenVal = isLeftPart ? openL : openR;
      const closeFade = eyeOpenVal < 0.16 ? Math.max(0, (eyeOpenVal - 0.04) / 0.12) : 1;
      opacity *= Math.max(0, 1 - eyeClosedF * 1.15) * closeFade;
    } else if (role === PartRole.EYE_STARRY) {
      // Support rigs (like Dafeiyu) where eye_*_starry defaults to opacity: 0 in manifest
      const starryBase = part.meta.opacity > 0.001 ? part.meta.opacity : 1.0;
      const eyeOpenVal = isLeftPart ? openL : openR;
      const closeFade = eyeOpenVal < 0.16 ? Math.max(0, (eyeOpenVal - 0.04) / 0.12) : 1;
      opacity = starryBase * starry * Math.max(0, 1 - eyeClosedF * 1.2) * closeFade;
    } else if (role === PartRole.EYE_CREASE) {
      const eyeOpenVal = isLeftPart ? openL : openR;
      const closeFade = eyeOpenVal < 0.22 ? Math.max(0, (eyeOpenVal - 0.06) / 0.16) : 1;
      opacity *= Math.max(0, 1 - eyeClosedF * 1.15) * closeFade;
    }

    if (role === PartRole.MOUTH_CLOSED) {
      opacity *= Math.max(0, Math.min(1, 1 - (mouthOpen - 0.04) * 7.0));
    } else if (role === PartRole.MOUTH_POUT) {
      opacity *= this.fOpenAlpha * this.fPoutBlend;
    } else if (role === PartRole.MOUTH_CAVITY || role === PartRole.MOUTH_TONGUE) {
      opacity *= this.fOpenAlpha * (1 - this.fPoutBlend * 0.96);
    } else if (role === PartRole.MOUTH_TEETH) {
      opacity *=
        this.fOpenAlpha *
        (1 - this.fPoutBlend * 0.96) *
        Math.max(0.18, 1 - mouthPucker * 0.65 - mouthFunnel * 0.35);
    } else if (role === PartRole.MOUTH_GENERIC) {
      opacity *= Math.max(0.15, this.fOpenAlpha);
    }

    // STRICT: Only LangCore's cybernetic cat ears trigger LED glow (Dafeiyu head_fin_L/R never do)
    if (role === PartRole.CAT_EAR) {
      ledGlow = Math.max(0, (p.ParamCatEarGlow - 0.45) * 0.95);
    }
    if (role === PartRole.BUTTERFLY) {
      sparkleBoost = 0.25 + (smileL + smileR) * 0.2 + Math.abs(p.ParamCatEarBounce) * 0.35;
    }
    if (role === PartRole.FACE_BASE) {
      // Avoid double-stacking shader cheek blush on rigs that already provide dedicated blush_L/R parts
      const hasDedicatedBlush = this.partMap.has('blush_L') || this.partMap.has('blush_R');
      cheekBlush = hasDedicatedBlush ? 0 : Math.max(0, p.ParamCheek);
    }
    if (role === PartRole.BLUSH) {
      opacity *= Math.max(0.15, Math.min(0.88, 0.2 + p.ParamCheek * 0.68));
    }
    if (
      role === PartRole.EYE_HIGHLIGHT_MAIN ||
      role === PartRole.EYE_HIGHLIGHT_SUB ||
      role === PartRole.EYE_STARRY
    ) {
      sparkleBoost = 0.7 + (smileL + smileR) * 0.35 + starry * 0.45;
    } else if (part.isIrisGlow) {
      sparkleBoost = 0.42 + (smileL + smileR) * 0.25 + starry * 0.35;
    } else if (part.isTailGlow) {
      sparkleBoost = 0.22 + Math.abs(p.ParamTailSway) * 0.25;
    }
    if (role === PartRole.NECK_SHADOW) {
      opacity *= Math.max(0.35, Math.min(1.0, 0.72 - ay * 0.35));
    }

    const rootX = part.rootX;
    const rootY = part.rootY;
    const boxCx = b.x + b.w * 0.5;
    const boxCy = b.y + b.h * 0.5;
    const strandLag = part.hashPhase * 0.14;
    const tailSpine = anchors.tailSpine;

    // Precompute unified shoulder/fin/headdress/hair parent anchors for zero-seam sub-parts
    const isLeftArm = part.sideSign >= 0;
    const armShX = isLeftArm
      ? anchors.hasArmL ? anchors.armLRootX : rootX
      : anchors.hasArmR ? anchors.armRRootX : rootX;
    const armShY = isLeftArm
      ? anchors.hasArmL ? anchors.armLRootY : rootY
      : anchors.hasArmR ? anchors.armRRootY : rootY;
    const armTopY = isLeftArm
      ? anchors.hasArmL ? anchors.armLTopY : b.y
      : anchors.hasArmR ? anchors.armRTopY : b.y;
    const armH = isLeftArm
      ? anchors.hasArmL ? anchors.armLH : Math.max(1, b.h)
      : anchors.hasArmR ? anchors.armRH : Math.max(1, b.h);

    const sideParentRootX = isLeftPart
      ? anchors.hasSideHairL ? anchors.sideHairLRootX : rootX
      : anchors.hasSideHairR ? anchors.sideHairRRootX : rootX;
    const sideParentRootY = isLeftPart
      ? anchors.hasSideHairL ? anchors.sideHairLRootY : rootY
      : anchors.hasSideHairR ? anchors.sideHairRRootY : rootY;
    const sideParentTopY = isLeftPart
      ? anchors.hasSideHairL ? anchors.sideHairLTopY : b.y
      : anchors.hasSideHairR ? anchors.sideHairRTopY : b.y;
    const sideParentH = isLeftPart
      ? anchors.hasSideHairL ? anchors.sideHairLH : Math.max(1, b.h)
      : anchors.hasSideHairR ? anchors.sideHairRH : Math.max(1, b.h);

    const finRootX =
      role === PartRole.HEAD_FIN
        ? isLeftPart
          ? anchors.hasHeadFinL ? anchors.headFinLRootX : rootX
          : anchors.hasHeadFinR ? anchors.headFinRRootX : rootX
        : rootX;
    const finRootY =
      role === PartRole.HEAD_FIN
        ? isLeftPart
          ? anchors.hasHeadFinL ? anchors.headFinLRootY : rootY
          : anchors.hasHeadFinR ? anchors.headFinRRootY : rootY
        : rootY;

    const hdRootX = !part.isBowHead && anchors.hasHeaddressBase ? anchors.headdressRootX : rootX;
    const hdRootY = !part.isBowHead && anchors.hasHeaddressBase ? anchors.headdressRootY : rootY;
    const eyeScleraH = isLeftPart ? anchors.eyeLScleraH : anchors.eyeRScleraH;

    for (let i = 0; i < base.length; i += 2) {
      const bx0 = base[i];
      const by0 = base[i + 1];
      const u = uvs[i];
      const v = uvs[i + 1];

      let x = bx0;
      let y = by0;

      switch (role) {
        case PartRole.BODY_INNER: {
          if (by0 < this.fNeckCollarY) {
            this.applyNeckDeformInPlace(x, y);
            x = this.tmpX;
            y = this.tmpY;
          } else {
            const chestBell = Math.sin(
              Math.min(1, Math.max(0, (by0 - this.fNeckCollarY) / 240)) * Math.PI
            );
            x += (u - 0.5) * chestBell * breath * 4.8;
            this.evalBodyPointInPlace(x, y, 1.0, true);
            x = this.tmpX;
            y = this.tmpY;
          }
          break;
        }
        case PartRole.BODY_GENERIC: {
          if (part.isNeckSubPart && by0 < this.fNeckCollarY) {
            this.applyNeckDeformInPlace(x, y);
            x = this.tmpX;
            y = this.tmpY;
          } else {
            const chestBell = Math.sin(Math.min(1, Math.max(0, v)) * Math.PI);
            x += (u - 0.5) * chestBell * breath * 3.8;
            this.evalBodyPointInPlace(x, y, 1.0, true);
            x = this.tmpX;
            y = this.tmpY;
          }
          break;
        }
        case PartRole.JACKET_TORSO: {
          const lapelSpread =
            (u - 0.5) * (breath * 7.8 + Math.abs(bx) * 3.5) * (0.35 + v * 0.65);
          const hemFloat = p.ParamSkirtSway * 7.0 * v * Math.sqrt(v);
          x += lapelSpread + hemFloat;
          this.evalBodyPointInPlace(x, y, 1.1, true);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.SKIRT_PLEATED: {
          evalCubicWarpDeltaInto(u, v, this.skirtWarpDx, this.skirtWarpDy, this.warpOut);
          x += this.warpOut[0];
          y += this.warpOut[1];
          this.evalBodyPointInPlace(x, y, 1.05, true);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.CLOTH_SWAY: {
          // Ride the EXACT unified 4x4 Bezier skirt cloth field so panels, gold trim,
          // petticoats, apron, frills, and whale badge stay 100% locked with zero sliding!
          if (anchors.hasSkirtBounds) {
            const su = Math.max(0, Math.min(1, (bx0 - anchors.skirtX) / anchors.skirtW));
            const sv = Math.max(0, Math.min(1, (by0 - anchors.skirtY) / anchors.skirtH));
            evalCubicWarpDeltaInto(su, sv, this.skirtWarpDx, this.skirtWarpDy, this.warpOut);
            const panelMult = part.isSkirtPanel ? 1 + strandLag * 0.35 : 1.0;
            x += this.warpOut[0] * panelMult;
            y += this.warpOut[1];
            if (part.isSkirtRibbon) {
              const tipPow = v * Math.sqrt(v);
              x += p.ParamRibbonSway * 10 * tipPow;
              y -= Math.abs(p.ParamRibbonSway) * 2.5 * tipPow;
            }
          } else {
            const midW = Math.sin(v * Math.PI * 0.85);
            const tipPow = v * Math.sqrt(v);
            x += p.ParamSkirtSway * (18 * midW + 26 * tipPow) + p.ParamRibbonSway * 8 * tipPow;
            y -= Math.abs(p.ParamSkirtSway) * 5.2 * tipPow;
          }
          this.evalBodyPointInPlace(x, y, 1.05, true);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.STRAP: {
          const isLeft = part.sideSign >= 0;
          const tipPow = Math.pow(v, 1.55);
          x += p.ParamRibbonSway * 22 * tipPow + (isLeft ? 1 : -1) * breath * 2.2 * tipPow;
          y -= Math.abs(p.ParamRibbonSway) * 4.5 * tipPow;
          this.rotate2DInPlace(x, y, rootX, rootY, p.ParamRibbonSway * 0.12);
          this.evalBodyPointInPlace(this.tmpX, this.tmpY, 1.14, true);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.HIP_POUCH: {
          const pouchWeight = Math.min(1, v / 0.42);
          const ribbonExtra = Math.pow(Math.max(0, (v - 0.32) / 0.68), 1.45);
          x += p.ParamSkirtSway * 14 * pouchWeight + p.ParamRibbonSway * 32 * ribbonExtra;
          y -= Math.abs(p.ParamRibbonSway) * 5.5 * ribbonExtra;
          this.rotate2DInPlace(
            x,
            y,
            rootX,
            rootY,
            p.ParamSkirtSway * 0.08 + p.ParamRibbonSway * 0.09
          );
          this.evalBodyPointInPlace(this.tmpX, this.tmpY, 1.12, true);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.WAIST_RIBBON: {
          const midW = Math.sin(v * Math.PI * 0.85);
          const tipPow = Math.pow(Math.max(0, (v - 0.16) / 0.84), 1.45);
          x +=
            (p.ParamSkirtSway * 16 * midW + p.ParamRibbonSway * 38 * tipPow + breath * 3.0 * tipPow) *
            (1 + strandLag * 0.25);
          y -= Math.abs(p.ParamRibbonSway) * 7.5 * tipPow;
          this.rotate2DInPlace(
            x,
            y,
            rootX,
            rootY,
            p.ParamSkirtSway * 0.06 + p.ParamRibbonSway * 0.13
          );
          this.evalBodyPointInPlace(this.tmpX, this.tmpY, 1.09, true);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.RIBBON: {
          const tipPow = Math.pow(v, 1.35);
          x +=
            (Math.sin(v * Math.PI) * p.ParamSkirtSway * 10 + p.ParamRibbonSway * 34 * tipPow) *
            (1 + strandLag * 0.25);
          y -= Math.abs(p.ParamRibbonSway) * 6.5 * tipPow;
          this.rotate2DInPlace(x, y, rootX, rootY, p.ParamRibbonSway * 0.16);
          this.evalBodyPointInPlace(this.tmpX, this.tmpY, 0.96, true);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.WHALE_TAIL: {
          // Continuous 3-stage S-wave along the shared tail spine across base/mid_1/mid_2/fin_L/fin_R/glow
          // (exact continuity at every overlapping pixel — zero seam, zero glow drift!)
          const proj =
            (x - tailSpine.rootX) * tailSpine.dirX + (y - tailSpine.rootY) * tailSpine.dirY;
          const s = Math.max(0, Math.min(1, proj / tailSpine.maxProj));
          const wave1 = Math.sin(s * Math.PI * 1.15);
          const sTip = Math.pow(s, 1.55);
          const travelingWave = this.fTailTravelActive
            ? Math.sin(s * Math.PI * 1.75 - timeSec * 2.1) *
              (2.6 + Math.abs(p.ParamTailSway) * 5.5) *
              s
            : 0;
          const amp1 = (p.ParamTailSway * 22 + bx * 8.0) * wave1;
          const amp2 = (p.ParamTailSway * 40 - bx * 10.0) * sTip;
          const dispPerp = amp1 + amp2 + travelingWave;
          const dispSpine = -Math.abs(p.ParamTailSway) * 6.5 * sTip + (breath - 0.5) * 3.5 * s;

          x += tailSpine.perpX * dispPerp + tailSpine.dirX * dispSpine;
          y += tailSpine.perpY * dispPerp + tailSpine.dirY * dispSpine;
          const rotBase = p.ParamTailSway * 0.14 - bzRad * 0.28 + bx * 0.06;
          this.rotate2DInPlace(
            x,
            y,
            tailSpine.rootX,
            tailSpine.rootY,
            rotBase * Math.min(1, s * 1.35)
          );
          this.evalBodyPointInPlace(this.tmpX, this.tmpY, 0.92, true);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.ARM_LIMB: {
          // All arm sub-parts (arm, puff, cuff, hand) share the exact shoulder pivot & armV!
          const armParam = isLeftArm ? p.ParamArmL : p.ParamArmR;
          const breathSwing = (breath - 0.5) * 0.048 * (isLeftArm ? -1 : 1);
          const physicsSwing = p.ParamSkirtSway * 0.058 + bzRad * 0.25;
          const manualSwing = armParam * 0.25 * (isLeftArm ? -1 : 1);
          const armV = Math.max(0, Math.min(1, (by0 - armTopY) / armH));
          const cuffWeight = Math.pow(armV, 1.65);
          x += p.ParamRibbonSway * 9.5 * cuffWeight;

          this.rotate2DInPlace(x, y, armShX, armShY, breathSwing + physicsSwing + manualSwing);
          const armLocalX = this.tmpX - armShX;
          const armLocalY = this.tmpY - armShY;

          this.evalBodyPointInPlace(armShX, armShY, 1.0, true);
          const liveShX = this.tmpX;
          const liveShY = this.tmpY;
          const shUwRaw = (this.fBodyPivotY - armShY) / this.fUpperSpan;
          const shUw = shUwRaw < 0 ? 0 : shUwRaw > 1.05 ? 1.05 : shUwRaw;
          const shRollW = 0.32 + 0.68 * shUw;
          const shRoll = bzRad * 0.52 * (shRollW < 1 ? shRollW : 1);
          this.rotate2DInPlace(armLocalX, armLocalY, 0, 0, shRoll);
          x = liveShX + this.tmpX;
          y = liveShY + this.tmpY;
          break;
        }
        case PartRole.LOWER_BODY: {
          this.evalBodyPointInPlace(x, y, 0.98, false);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.CHEST_ACCESSORY: {
          x += (u - 0.5) * breath * 2.8;
          this.evalBodyPointInPlace(x, y, 1.04, true);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.NECK_SHADOW: {
          this.applyNeckDeformInPlace(x + ax * 4.5, y - ay * 4.5);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.TWINTAIL: {
          const sideSign = isLeftPart ? 1 : -1;
          const midW = Math.sin(v * Math.PI * 0.9);
          const tipW = Math.pow(v, 1.65);
          const asym = (isLeftPart ? 1.06 : 0.94) * (1 + strandLag * 0.25);
          const gravSwing = -azRad * 0.36;
          const sway1 = (p.ParamHairBack1 * 22 + p.ParamHairSide1 * 10) * asym;
          const sway2 = (p.ParamHairBack2 * 48 + p.ParamHairSide2 * 18) * asym;
          const outwardBreath =
            sideSign * (breath * 5.5 + Math.abs(p.ParamHairBack2) * 8.0) * tipW;
          x += sway1 * midW + sway2 * tipW + outwardBreath;
          y -= Math.abs(sway2) * 0.14 * tipW;
          this.rotate2DInPlace(
            x,
            y,
            rootX,
            rootY,
            p.ParamHairBack1 * 0.11 + gravSwing * Math.min(1, v * 1.4)
          );
          const parallaxX = -0.34 + ax * sideSign * 0.08 + part.hashPhase * 0.03;
          this.applyHeadTransformInPlace(this.tmpX, this.tmpY, parallaxX, -0.22, 0.045);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.BUTTERFLY: {
          const sideSign = isLeftPart ? 1 : -1;
          const flutter =
            ((smileL + smileR) * 0.5 * 0.1 + p.ParamCatEarBounce * 0.19) * sideSign;
          const wingStretch = 1 + p.ParamCatEarBounce * 0.06;
          x = rootX + (x - rootX) * wingStretch;
          y = rootY + (y - rootY) * (1 + Math.abs(p.ParamCatEarBounce) * 0.04);
          this.rotate2DInPlace(x, y, rootX, rootY, flutter);
          this.applyHeadTransformInPlace(this.tmpX, this.tmpY, -0.22, 0.06, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.BACK_HAIR_WARP: {
          evalCubicWarpDeltaInto(u, v, this.backHairWarpDx, this.backHairWarpDy, this.warpOut);
          x += this.warpOut[0];
          y += this.warpOut[1];
          this.applyHeadTransformInPlace(x, y, -0.45, -0.32, 0.04);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.HAIR_BACK_STRAND: {
          // Unified global vertical coordinate gv across hair_back_core + _upper + _lower + sheen!
          // Paired _upper/_lower strands share the exact same column phase -> zero horizontal tear!
          const gv = anchors.hasBackHairBounds
            ? Math.max(0, Math.min(1, (by0 - anchors.backHairTopY) / anchors.backHairH))
            : v;
          const midW = Math.sin(gv * Math.PI * 0.88);
          const tipW = Math.pow(gv, 1.6);
          const phaseScale = 1 + strandLag * 0.55;
          const sway1 = p.ParamHairBack1 * 18 * phaseScale;
          const sway2 = p.ParamHairBack2 * 36 * phaseScale;
          const sideSpread = ((bx0 - this.fHeadBase0X) / 220) * breath * 5.0 * tipW;
          x += sway1 * midW + sway2 * tipW + sideSpread;
          y -= Math.abs(sway2) * 0.15 * tipW;
          this.applyHeadTransformInPlace(x, y, -0.45, -0.32, 0.04);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.CAT_EAR:
        case PartRole.HEAD_FIN: {
          const sideSign = isLeftPart ? 1 : -1;
          const perk =
            ((smileL + smileR) * 0.5 * 0.12 + p.ParamCatEarBounce * 0.17) * sideSign;
          const squash = 1 + p.ParamCatEarBounce * 0.055;
          y = finRootY + (y - finRootY) * squash;
          this.rotate2DInPlace(x, y, finRootX, finRootY, perk);
          x = finRootX + (this.tmpX - finRootX) * (1 + ax * sideSign * 0.09);
          y = this.tmpY;
          this.applyHeadTransformInPlace(x, y, -0.14, 0.1, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.MAID_HEADDRESS: {
          const edgeFlex = Math.pow(Math.abs(u - 0.5) * 2, 1.4);
          if (part.isBowHead) {
            const wingSide = part.sideSign !== 0 ? part.sideSign : u < 0.5 ? -1 : 1;
            x = rootX + (x - rootX) * (1 + p.ParamCatEarBounce * 0.045);
            y += p.ParamCatEarBounce * 2.6 * edgeFlex;
            this.rotate2DInPlace(x, y, rootX, rootY, p.ParamCatEarBounce * 0.08 * wingSide);
          } else {
            y += p.ParamCatEarBounce * 2.0 * edgeFlex - breath * 1.0 * (1 - v);
            this.rotate2DInPlace(x, y, hdRootX, hdRootY, p.ParamCatEarBounce * 0.025);
          }
          this.applyHeadTransformInPlace(this.tmpX, this.tmpY, 0.38, 0.68, 0.048);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.EAR: {
          const sideSign = isLeftPart ? 1 : -1;
          x = rootX + (x - rootX) * Math.max(0.62, 1 + ax * sideSign * 0.2);
          this.applyHeadTransformInPlace(x, y, -0.32, -0.18, 0.04);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.FACE_BASE: {
          evalCubicWarpDeltaInto(u, v, this.faceWarpDx, this.faceWarpDy, this.warpOut);
          x += this.warpOut[0];
          y += this.warpOut[1];
          const chinLock = 1 - Math.pow(Math.max(0, (v - 0.58) / 0.42), 1.5) * 0.68;
          this.applyHeadTransformInPlace(x, y, 0.42 * chinLock, 0.36 * chinLock, 0.055);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.FACE_EXTRA: {
          this.applyHeadTransformInPlace(x, y, 0.45, 0.38, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.BLUSH: {
          x += (u - 0.5) * cheekPuff * 4.5;
          this.applyHeadTransformInPlace(x, y, 0.58, 0.52, 0.052);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.NOSE: {
          this.applyHeadTransformInPlace(x, y, 0.88, 0.78, 0.04);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.EYE_SCLERA: {
          const open = isLeftPart ? openL : openR;
          const smile = isLeftPart ? smileL : smileR;
          // Realistic anime blink: upper lid travels ~80% downward, lower lid rises ~20% upward
          const eyeCy = b.y + b.h * 0.80;
          const lidScaleY = 0.05 + Math.max(0.04, open) * 0.95;
          y = eyeCy + (y - eyeCy) * lidScaleY;
          if (smile > 0.01 && v > 0.50) {
            const arch = evalBezierPath1D(u, 0, 1.0, 1.0, 0);
            y -= smile * 4.2 * arch * ((v - 0.50) / 0.50);
          }
          const sideSign = isLeftPart ? 1 : -1;
          x = boxCx + (x - boxCx) * (1 - Math.max(0, -ax * sideSign) * 0.10);
          this.applyHeadTransformInPlace(x, y, 0.72, 0.68, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.EYE_IRIS: {
          const open = isLeftPart ? openL : openR;
          const gazeX = p.ParamEyeBallX * 9.5 + p.ParamEyeJellyX * 1.2;
          const gazeY = -p.ParamEyeBallY * 6.5 + p.ParamEyeJellyY * 1.0;
          const pupilScale = open > 1.02 ? 1 - (open - 1.02) * 0.20 : 1.0;
          const jellySquashX = 1 + p.ParamEyeJellyX * 0.038 - p.ParamEyeJellyY * 0.028;
          const jellySquashY = 1 - p.ParamEyeJellyX * 0.028 + p.ParamEyeJellyY * 0.042;
          x = boxCx + (x - boxCx) * pupilScale * jellySquashX + gazeX;
          y = boxCy + (y - boxCy) * pupilScale * jellySquashY + gazeY;
          const sideSign = isLeftPart ? 1 : -1;
          x = boxCx + (x - boxCx) * (1 - Math.max(0, -ax * sideSign) * 0.09);
          this.applyHeadTransformInPlace(x, y, 0.74, 0.69, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.EYE_HIGHLIGHT_MAIN: {
          const open = isLeftPart ? openL : openR;
          const gazeX = p.ParamEyeBallX * 10.0 + p.ParamEyeJellyX * 3.6;
          const gazeY = -p.ParamEyeBallY * 6.8 + p.ParamEyeJellyY * 3.0;
          const blinkSquishY = 0.68 + Math.min(1, open) * 0.32;
          const blinkSpreadX = 1 + (1 - Math.min(1, open)) * 0.18;
          x = boxCx + (x - boxCx) * blinkSpreadX + gazeX;
          y = boxCy + (y - boxCy) * blinkSquishY + gazeY;
          const sideSign = isLeftPart ? 1 : -1;
          x = boxCx + (x - boxCx) * (1 - Math.max(0, -ax * sideSign) * 0.09);
          this.applyHeadTransformInPlace(x, y, 0.76, 0.70, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.EYE_HIGHLIGHT_SUB: {
          x += p.ParamEyeBallX * 9.0 - p.ParamEyeJellyX * 1.8;
          y += -p.ParamEyeBallY * 6.0 + p.ParamEyeJellyY * 2.2;
          const sideSign = isLeftPart ? 1 : -1;
          x = boxCx + (x - boxCx) * (1 - Math.max(0, -ax * sideSign) * 0.09);
          this.applyHeadTransformInPlace(x, y, 0.75, 0.70, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.EYE_STARRY: {
          const twinkle = 0.62 + 0.08 * Math.sin(timeSec * 5.2 + (isLeftPart ? 0.8 : 0));
          const starRot = Math.sin(timeSec * 2.4 + (isLeftPart ? 0.5 : 0)) * 0.07;
          const gazeX = p.ParamEyeBallX * 9.6 + p.ParamEyeJellyX * 3.0;
          const gazeY = -p.ParamEyeBallY * 6.5 + p.ParamEyeJellyY * 2.6;
          x = boxCx + (x - boxCx) * twinkle;
          y = boxCy + (y - boxCy) * twinkle;
          this.rotate2DInPlace(x, y, boxCx, boxCy, starRot);
          x = this.tmpX + gazeX;
          y = this.tmpY + gazeY;
          const sideSign = isLeftPart ? 1 : -1;
          x = boxCx + (x - boxCx) * (1 - Math.max(0, -ax * sideSign) * 0.09);
          this.applyHeadTransformInPlace(x, y, 0.76, 0.70, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.EYE_LASHES_UPPER: {
          const open = isLeftPart ? openL : openR;
          const smile = isLeftPart ? smileL : smileR;
          const lidScaleY = 0.05 + Math.max(0.04, Math.min(1, open)) * 0.95;
          const closeSpan = 1 - lidScaleY;
          const wideAmt = Math.max(0, open - 1);
          const dropCurve = evalBezierPath1D(u, 0.76, 1.04, 1.04, 0.76);
          y += closeSpan * eyeScleraH * 0.78 * dropCurve - wideAmt * 4.5 * dropCurve;
          if (smile > 0.01) {
            const smileArc = evalBezierPath1D(u, 0.15, -0.45, -0.45, 0.15);
            y += smile * 3.2 * smileArc;
          }
          const wingWeight = isLeftPart ? Math.pow(u, 2.2) : Math.pow(1 - u, 2.2);
          y += p.ParamLashWiggle * 3.0 * wingWeight;
          x += p.ParamLashWiggle * 1.1 * wingWeight * (isLeftPart ? 1 : -1);
          const sideSign = isLeftPart ? 1 : -1;
          x = boxCx + (x - boxCx) * (1 - Math.max(0, -ax * sideSign) * 0.10);
          this.applyHeadTransformInPlace(x, y, 0.73, 0.69, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.EYE_LASHES_LOWER: {
          const open = isLeftPart ? openL : openR;
          const smile = isLeftPart ? smileL : smileR;
          const lidScaleY = 0.05 + Math.max(0.04, open) * 0.95;
          const lowerLift = (1 - lidScaleY) * eyeScleraH * 0.20;
          const arch = evalBezierPath1D(u, 0.1, 1.0, 1.0, 0.1);
          y -= lowerLift + smile * 4.2 * arch;
          const sideSign = isLeftPart ? 1 : -1;
          x = boxCx + (x - boxCx) * (1 - Math.max(0, -ax * sideSign) * 0.10);
          this.applyHeadTransformInPlace(x, y, 0.72, 0.68, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.EYE_CREASE: {
          const open = isLeftPart ? openL : openR;
          const smile = isLeftPart ? smileL : smileR;
          const lidScaleY = 0.05 + Math.max(0.04, Math.min(1, open)) * 0.95;
          const closeSpan = 1 - lidScaleY;
          const wideAmt = Math.max(0, open - 1);
          const curve = evalBezierPath1D(u, 0.5, 1.08, 1.08, 0.5);
          y += closeSpan * eyeScleraH * 0.56 * curve - wideAmt * 5.0 * curve - smile * 1.8 * curve;
          const sideSign = isLeftPart ? 1 : -1;
          x = boxCx + (x - boxCx) * (1 - Math.max(0, -ax * sideSign) * 0.10);
          this.applyHeadTransformInPlace(x, y, 0.74, 0.70, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.EYE_CLOSED: {
          const smile = isLeftPart ? smileL : smileR;
          const arch = evalBezierPath1D(u, 0.1, 1.1, 1.1, 0.1);
          y += (0.55 - smile) * 6.0 * arch;
          const sideSign = isLeftPart ? 1 : -1;
          x = boxCx + (x - boxCx) * (1 - Math.max(0, -ax * sideSign) * 0.10);
          this.applyHeadTransformInPlace(x, y, 0.73, 0.69, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.EYE_GENERIC: {
          const open = isLeftPart ? openL : openR;
          const lidScaleY = 0.25 + Math.max(0.05, open) * 0.75;
          y = boxCy + (y - boxCy) * lidScaleY;
          const sideSign = isLeftPart ? 1 : -1;
          x = boxCx + (x - boxCx) * (1 - Math.max(0, -ax * sideSign) * 0.10);
          this.applyHeadTransformInPlace(x, y, 0.73, 0.69, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.BROW: {
          const browY = isLeftPart ? p.ParamBrowLY : p.ParamBrowRY;
          const browAngle = isLeftPart ? p.ParamBrowLAngle : p.ParamBrowRAngle;
          const browForm = isLeftPart ? p.ParamBrowLForm : p.ParamBrowRForm;
          const archCurve = evalBezierPath1D(u, -0.3, 1.0, 1.0, -0.3);
          y -= browForm * 3.8 * archCurve;
          const angleRad = browAngle * 0.22 * (isLeftPart ? -1 : 1);
          this.rotate2DInPlace(x, y, boxCx, boxCy, angleRad);
          x = this.tmpX;
          y = this.tmpY - browY * 10.5;
          this.applyHeadTransformInPlace(x, y, 0.76, 0.74, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.MOUTH_CLOSED: {
          const cornerCurve = evalBezierPath1D(u, 1.0, -0.15, -0.15, 1.0);
          const widthFactor = Math.max(0.45, 0.92 + mouthForm * 0.22 - mouthPucker * 0.36);
          x = boxCx + (x - boxCx) * widthFactor + this.fMouthShiftX;
          y -= mouthForm * 5.0 * cornerCurve;
          y -= mouthX * (u - 0.5) * 6.0;
          this.applyHeadTransformInPlace(x, y, 0.76, 0.70, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.MOUTH_POUT: {
          const poutScaleX = 0.72 + mouthFunnel * 0.40 - mouthPucker * 0.20;
          const poutScaleY = 0.52 + mouthOpen * 0.68 + mouthFunnel * 0.16 - mouthPucker * 0.14;
          x = boxCx + (x - boxCx) * poutScaleX + this.fMouthShiftX * 0.85;
          y = boxCy + (y - boxCy) * poutScaleY;
          this.applyHeadTransformInPlace(x, y, 0.77, 0.71, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.MOUTH_CAVITY: {
          const topY = b.y + b.h * 0.24;
          const cornerLift = evalBezierPath1D(u, 1.0, 0.0, 0.0, 1.0) * (1 - v * 0.65);
          x = boxCx + (x - boxCx) * Math.max(0.42, this.fMouthScaleX) + this.fMouthShiftX;
          y = topY + (y - topY) * this.fMouthScaleY - mouthForm * 4.2 * cornerLift;
          y -= mouthX * (u - 0.5) * 4.8;
          this.applyHeadTransformInPlace(x, y, 0.76, 0.70, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.MOUTH_TEETH: {
          const topY = b.y + b.h * 0.22;
          x = boxCx + (x - boxCx) * Math.max(0.55, this.fMouthScaleX * 0.94) + this.fMouthShiftX * 0.96;
          y = topY + (y - topY) * (0.55 + mouthOpen * 0.45) - mouthForm * 1.5 - mouthX * (u - 0.5) * 3.6;
          this.applyHeadTransformInPlace(x, y, 0.76, 0.70, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.MOUTH_TONGUE: {
          const topY = b.y + b.h * 0.15;
          x = boxCx + (x - boxCx) * Math.max(0.5, this.fMouthScaleX * 0.95) + this.fMouthShiftX * 0.96;
          y = topY + (y - topY) * (0.38 + mouthOpen * 0.8) + mouthOpen * 3.2 + mouthPucker * 2.2 - mouthX * (u - 0.5) * 3.6;
          this.applyHeadTransformInPlace(x, y, 0.76, 0.70, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.MOUTH_GENERIC: {
          x = boxCx + (x - boxCx) * Math.max(0.5, this.fMouthScaleX) + this.fMouthShiftX;
          y = boxCy + (y - boxCy) * (0.4 + mouthOpen * 0.65);
          this.applyHeadTransformInPlace(x, y, 0.76, 0.70, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.HAIR_SIDE: {
          // Sub-segments (_mid / _tip) share parent hair_side_L/R root & continuous gv -> zero seam!
          const gv = Math.max(0, Math.min(1, (by0 - sideParentTopY) / sideParentH));
          const midW = Math.sin(gv * Math.PI * 0.85);
          const tipW = Math.pow(gv, 1.75);
          const asym = (isLeftPart ? 1.05 : 0.95) * (1 + strandLag * 0.35);
          const swayX = (p.ParamHairSide1 * 15 * midW + p.ParamHairSide2 * 30 * tipW) * asym;
          const liftY = -Math.abs(p.ParamHairSide2) * 6.0 * tipW;
          x += swayX;
          y += liftY;
          this.rotate2DInPlace(x, y, sideParentRootX, sideParentRootY, p.ParamHairSide1 * 0.07);
          const sideSign = isLeftPart ? 1 : -1;
          const parallaxX = 0.76 + ax * sideSign * 0.12;
          this.applyHeadTransformInPlace(this.tmpX, this.tmpY, parallaxX, 0.76, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.HAIR_BANGS: {
          const gv = anchors.hasBangsBounds
            ? Math.max(0, Math.min(1, (by0 - anchors.bangsTopY) / anchors.bangsH))
            : v;
          const tipW = Math.pow(Math.max(0, (gv - 0.18) / 0.82), 1.65);
          const phaseScale = 1 + strandLag * 0.4;
          x += p.ParamHairFront * 15 * tipW * phaseScale;
          y -= Math.abs(p.ParamHairFront) * 2.8 * tipW;
          this.applyHeadTransformInPlace(x, y, 0.88, 0.82, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.AHOGE: {
          const tipFlex = 1 - v;
          y = rootY + (y - rootY) * (1 + p.ParamCatEarBounce * 0.085);
          x += p.ParamAhoge * 11 * tipFlex * tipFlex;
          this.rotate2DInPlace(x, y, rootX, rootY, p.ParamAhoge * 0.36);
          this.applyHeadTransformInPlace(this.tmpX, this.tmpY, 0.72, 0.88, 0.04);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.PROP_HEAD: {
          // Head-mounted props (e.g. ribbon headband, helmet) follow head tilt & bounce cleanly
          y -= p.ParamCatEarBounce * 2.2;
          this.rotate2DInPlace(x, y, rootX, rootY, p.ParamAhoge * 0.025);
          this.applyHeadTransformInPlace(this.tmpX, this.tmpY, 0.72, 0.70, 0.055);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.PROP_FACE: {
          // Face-mounted eyewear/accessories stay locked onto the eyes & nose bridge at every head angle
          this.applyHeadTransformInPlace(x, y, 0.79, 0.73, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.PROP_POSE_ARM: {
          // Raised gesture arm (e.g. playful index-finger-to-chin pose): pivots from shoulder with subtle breathing
          // and smoothly blends head tilt near the raised fingertip (top of bounds, v -> 0) so finger tracks chin!
          const handWeight = Math.pow(Math.max(0, 1 - v), 1.45);
          const breathLift = -(breath - 0.5) * 4.5 * handWeight;
          const microSway = Math.sin(timeSec * 2.1 + part.hashPhase * 2.5) * 1.8 * handWeight;
          const armSwing = (rootX < this.fHeadBase0X ? p.ParamArmR : p.ParamArmL) * 0.08;
          this.rotate2DInPlace(x, y, rootX, rootY, armSwing);
          const bx1 = this.tmpX + microSway;
          const by1 = this.tmpY + breathLift;
          this.evalBodyPointInPlace(bx1, by1, 1.0, true);
          const bodyX = this.tmpX;
          const bodyY = this.tmpY;
          // Blend gentle head-follow at raised fingertip so finger stays gracefully aligned with chin/lips
          this.applyHeadTransformInPlace(bx1, by1, 0.52, 0.48, 0.04);
          const blendH = 0.55 * handWeight;
          x = bodyX * (1 - blendH) + this.tmpX * blendH;
          y = bodyY * (1 - blendH) + this.tmpY * blendH;
          break;
        }
        case PartRole.PROP_HAND: {
          // Held props (steaming rice bowl, stainless-steel rice basin) follow arm sway + breathing bob
          const isRightHand = rootX < this.fHeadBase0X;
          const armSwing = isRightHand ? p.ParamArmR : p.ParamArmL;
          const bob = Math.sin(timeSec * 2.2 + part.hashPhase * 3.1) * 3.4 - this.fBreath * 3.2;
          const sway = Math.cos(timeSec * 1.5 + part.hashPhase * 2.4) * 2.2 + p.ParamRibbonSway * 5.0;
          this.rotate2DInPlace(x, y, rootX, rootY, armSwing * 0.14 + Math.sin(timeSec * 1.8 + part.hashPhase * 3.0) * 0.028);
          this.evalBodyPointInPlace(this.tmpX + sway + armSwing * 10, this.tmpY + bob - Math.abs(armSwing) * 4, 0.45, true);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.PROP_FLOAT: {
          // Floating meme badges & plushie (Server Busy, DeepThink, Blue Whale plushie)
          const bob = Math.sin(timeSec * 2.4 + part.hashPhase * 4.2) * 5.2;
          const drift = Math.cos(timeSec * 1.6 + part.hashPhase * 2.8) * 2.4;
          const tilt = Math.sin(timeSec * 1.9 + part.hashPhase * 3.5) * 0.042 + (this.fAzRad * 0.25);
          this.rotate2DInPlace(x, y, rootX, rootY, tilt);
          x = this.tmpX + drift + this.fAx * 0.26;
          y = this.tmpY + bob + this.fAy * 0.16;
          break;
        }
        case PartRole.FALLBACK_HEAD: {
          this.applyHeadTransformInPlace(x, y, 0.35, 0.35, 0.05);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
        case PartRole.FALLBACK_BODY:
        default: {
          this.evalBodyPointInPlace(x, y, 1.0, true);
          x = this.tmpX;
          y = this.tmpY;
          break;
        }
      }

      dst[i] = x;
      dst[i + 1] = y;
    }

    part.liveOpacity = opacity;
    part.liveLedGlow = ledGlow;
    part.liveCheekBlush = cheekBlush;
    part.liveSparkleBoost = sparkleBoost;
    part.needsDeform = false;
    part.bufferDirty = true;
    part.lastMetaOpacity = part.meta.opacity;
  }

  private setStencilTest(enabled: boolean): void {
    if (this.cachedStencilTest !== enabled) {
      if (enabled) this.gl.enable(this.gl.STENCIL_TEST);
      else this.gl.disable(this.gl.STENCIL_TEST);
      this.cachedStencilTest = enabled;
    }
  }

  private setColorMask(writeColor: boolean): void {
    if (this.cachedColorMask !== writeColor) {
      this.gl.colorMask(writeColor, writeColor, writeColor, writeColor);
      this.cachedColorMask = writeColor;
    }
  }

  private setBlend(enabled: boolean, src: number, dst: number): void {
    if (this.cachedBlendEnabled !== enabled) {
      if (enabled) this.gl.enable(this.gl.BLEND);
      else this.gl.disable(this.gl.BLEND);
      this.cachedBlendEnabled = enabled;
    }
    if (enabled && (this.cachedBlendSrc !== src || this.cachedBlendDst !== dst)) {
      this.gl.blendFunc(src, dst);
      this.cachedBlendSrc = src;
      this.cachedBlendDst = dst;
    }
  }

  private drawPartMesh(
    part: LoadedPart,
    opacity: number,
    ledGlow: number,
    cheekBlush: number,
    sparkleBoost: number,
    mode: 0 | 1 | 2 | 3,
    offsetX = 0,
    offsetY = 0
  ): void {
    const gl = this.gl;

    if (part.bufferDirty) {
      if (this.cachedArrayBuffer !== part.vertexBuffer) {
        gl.bindBuffer(gl.ARRAY_BUFFER, part.vertexBuffer);
        this.cachedArrayBuffer = part.vertexBuffer;
      }
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, part.deformedPositions);
      part.bufferDirty = false;
    }

    const targetVao = mode === 1 ? part.wireVao : part.vao;
    if (this.cachedVao !== targetVao) {
      gl.bindVertexArray(targetVao);
      this.cachedVao = targetVao;
    }

    if (mode !== 1) {
      if (this.cachedTexUnit !== 0) {
        gl.activeTexture(gl.TEXTURE0);
        this.cachedTexUnit = 0;
      }
      if (this.cachedBoundTexture !== part.texture) {
        gl.bindTexture(gl.TEXTURE_2D, part.texture);
        this.cachedBoundTexture = part.texture;
      }
      if (!this.cachedTexUniformBound) {
        gl.uniform1i(this.uTex, 0);
        this.cachedTexUniformBound = true;
      }
    }

    if (this.cachedOffsetX !== offsetX || this.cachedOffsetY !== offsetY) {
      gl.uniform2f(this.uOffsetPx, offsetX, offsetY);
      this.cachedOffsetX = offsetX;
      this.cachedOffsetY = offsetY;
    }
    if (this.cachedOpacity !== opacity) {
      gl.uniform1f(this.uOpacity, opacity);
      this.cachedOpacity = opacity;
    }
    if (this.cachedAlphaCutoff !== 0.32) {
      gl.uniform1f(this.uAlphaCutoff, 0.32);
      this.cachedAlphaCutoff = 0.32;
    }
    if (this.cachedLedGlow !== ledGlow) {
      gl.uniform1f(this.uLedGlow, ledGlow);
      this.cachedLedGlow = ledGlow;
    }
    if (this.cachedCheekBlush !== cheekBlush) {
      gl.uniform1f(this.uCheekBlush, cheekBlush);
      this.cachedCheekBlush = cheekBlush;
    }
    if (this.cachedSparkleBoost !== sparkleBoost) {
      gl.uniform1f(this.uSparkleBoost, sparkleBoost);
      this.cachedSparkleBoost = sparkleBoost;
    }
    if (this.cachedMode !== mode) {
      gl.uniform1i(this.uMode, mode);
      this.cachedMode = mode;
    }

    if (mode === 1) {
      gl.drawElements(gl.LINES, part.wireIndexCount, gl.UNSIGNED_SHORT, 0);
    } else {
      gl.drawElements(gl.TRIANGLES, part.indexCount, gl.UNSIGNED_SHORT, 0);
    }
  }

  public render(params: ParamValues, options: RenderOptions): void {
    if (this.contextLost) return;
    const gl = this.gl;
    const manifest = this.manifest;
    const anchors = this.anchors;
    if (!manifest || !anchors || this.parts.length === 0) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const displayW = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const displayH = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== displayW || this.canvas.height !== displayH) {
      this.canvas.width = displayW;
      this.canvas.height = displayH;
    }

    this.setStencilTest(false);
    this.setColorMask(true);
    gl.viewport(0, 0, displayW, displayH);
    gl.clearStencil(0);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);

    if (this.cachedProgram !== this.program) {
      gl.useProgram(this.program);
      this.cachedProgram = this.program;
      this.cachedTexUniformBound = false;
    }

    if (this.cachedCanvasW !== manifest.canvasWidth || this.cachedCanvasH !== manifest.canvasHeight) {
      gl.uniform2f(this.uCanvasSize, manifest.canvasWidth, manifest.canvasHeight);
      this.cachedCanvasW = manifest.canvasWidth;
      this.cachedCanvasH = manifest.canvasHeight;
    }
    if (this.cachedViewportW !== displayW || this.cachedViewportH !== displayH) {
      gl.uniform2f(this.uViewportSize, displayW, displayH);
      this.cachedViewportW = displayW;
      this.cachedViewportH = displayH;
    }
    if (this.cachedZoom !== options.zoom) {
      gl.uniform1f(this.uZoom, options.zoom);
      this.cachedZoom = options.zoom;
    }
    if (this.cachedPanX !== options.panX || this.cachedPanY !== options.panY) {
      gl.uniform2f(this.uPan, options.panX, options.panY);
      this.cachedPanX = options.panX;
      this.cachedPanY = options.panY;
    }

    this.setBlend(true, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    const timeSec = performance.now() / 1000;
    const frameChanged = this.shouldDeformFrame(params);

    let anyDirty = frameChanged;
    if (!anyDirty) {
      for (let i = 0; i < this.parts.length; i++) {
        const part = this.parts[i];
        if (part.meta.visible && part.needsDeform) {
          anyDirty = true;
          break;
        }
      }
    }

    if (anyDirty) {
      this.prepareFrameKinematics(params, manifest, anchors, timeSec);
      for (let i = 0; i < this.parts.length; i++) {
        const part = this.parts[i];
        if (!part.meta.visible) continue;
        if (frameChanged || part.needsDeform) {
          this.deformPart(part, params, anchors);
        }
      }
    }

    const axNorm = params.ParamAngleX / 30;
    let hasVisibleBangs = false;
    for (let bi = 0; bi < this.primaryBangsParts.length; bi++) {
      const bp = this.primaryBangsParts[bi];
      if (bp.meta.visible && bp.liveOpacity > 0.02) {
        hasVisibleBangs = true;
        break;
      }
    }

    for (let i = 0; i < this.parts.length; i++) {
      const part = this.parts[i];
      if (!part.meta.visible || part.liveOpacity <= 0.004) continue;

      if (part.meta.clipBy) {
        const maskPart = this.partMap.get(part.meta.clipBy);
        if (maskPart && maskPart.meta.visible && maskPart.liveOpacity > 0.01) {
          this.setStencilTest(true);
          gl.clear(gl.STENCIL_BUFFER_BIT);
          this.setColorMask(false);
          gl.stencilFunc(gl.ALWAYS, 1, 0xff);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
          this.drawPartMesh(maskPart, 1, 0, 0, 0, 2);

          this.setColorMask(true);
          gl.stencilFunc(gl.EQUAL, 1, 0xff);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
          this.drawPartMesh(
            part,
            part.liveOpacity,
            part.liveLedGlow,
            part.liveCheekBlush,
            part.liveSparkleBoost,
            0
          );
          this.setStencilTest(false);
        }
      } else {
        this.drawPartMesh(
          part,
          part.liveOpacity,
          part.liveLedGlow,
          part.liveCheekBlush,
          part.liveSparkleBoost,
          0
        );
      }

      // Anime Pass 1: Dynamic Forehead Cast Shadow from primary Bangs (clipped strictly inside face_base!)
      if (part.role === PartRole.FACE_BASE && hasVisibleBangs) {
        this.setStencilTest(true);
        gl.clear(gl.STENCIL_BUFFER_BIT);
        this.setColorMask(false);
        gl.stencilFunc(gl.ALWAYS, 1, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
        this.drawPartMesh(part, 1, 0, 0, 0, 2);

        this.setColorMask(true);
        gl.stencilFunc(gl.EQUAL, 1, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
        const bangsShadowAlpha = this.renderConfig.bangsShadow.alpha;
        const bangsShadowOffsetY = this.renderConfig.bangsShadow.offsetY;
        for (let bi = 0; bi < this.primaryBangsParts.length; bi++) {
          const bp = this.primaryBangsParts[bi];
          if (!bp.meta.visible || bp.liveOpacity <= 0.02) continue;
          this.drawPartMesh(bp, bangsShadowAlpha * bp.meta.opacity, 0, 0, 0, 3, -axNorm * 4.5, bangsShadowOffsetY);
        }
        this.setStencilTest(false);
      }

      // Anime Pass 2: Translucent "透眉 & 透眼" Over-Bangs Pass (runs ONCE after all bangs strands!)
      if (this.lastBangsPartId !== null && part.meta.id === this.lastBangsPartId && hasVisibleBangs) {
        this.setStencilTest(true);
        gl.clear(gl.STENCIL_BUFFER_BIT);
        this.setColorMask(false);
        gl.stencilFunc(gl.ALWAYS, 1, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
        for (let bi = 0; bi < this.primaryBangsParts.length; bi++) {
          const bp = this.primaryBangsParts[bi];
          if (!bp.meta.visible || bp.liveOpacity <= 0.02) continue;
          this.drawPartMesh(bp, 1, 0, 0, 0, 2);
        }

        this.setColorMask(true);
        gl.stencilFunc(gl.EQUAL, 1, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);

        for (let li = 0; li < this.lashThroughParts.length; li++) {
          const tp = this.lashThroughParts[li];
          if (tp.meta.visible && tp.liveOpacity > 0.02) {
            this.drawPartMesh(tp, tp.liveOpacity * 0.28, 0, 0, 0, 0);
          }
        }

        for (let bi = 0; bi < this.browParts.length; bi++) {
          const bp = this.browParts[bi];
          if (bp.meta.visible && bp.liveOpacity > 0.02) {
            this.drawPartMesh(bp, bp.liveOpacity * 0.68, 0, 0, 0, 0);
          }
        }

        this.setStencilTest(false);
      }
    }

    if (options.showMeshWireframe) {
      this.setBlend(true, gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      for (let i = 0; i < this.parts.length; i++) {
        const part = this.parts[i];
        if (!part.meta.visible || part.liveOpacity <= 0.05) continue;
        this.drawPartMesh(part, 0.45, 0, 0, 0, 1);
      }
    }

    // Leave no dangling VAO bound after frame completion
    gl.bindVertexArray(null);
    this.cachedVao = null;
  }

  public isOpaqueAtClientPoint(
    clientX: number,
    clientY: number,
    alphaThreshold = 12
  ): boolean {
    if (this.disposed || this.gl.isContextLost()) return false;
    const rect = this.canvas.getBoundingClientRect();
    const coords = resolveCanvasPixelCoords(
      clientX,
      clientY,
      rect,
      this.canvas.width,
      this.canvas.height
    );
    if (!coords) return false;
    this.hitPixel[3] = 0;
    this.gl.readPixels(
      coords.glX,
      coords.glY,
      1,
      1,
      this.gl.RGBA,
      this.gl.UNSIGNED_BYTE,
      this.hitPixel
    );
    return this.hitPixel[3] >= alphaThreshold;
  }

  public captureSnapshot(): string {
    return this.canvas.toDataURL('image/png');
  }

  public dispose(): void {
    this.loadVersion++;
    this.disposed = true;
    this.canvas.removeEventListener('webglcontextlost', this.handleContextLost);
    this.canvas.removeEventListener('webglcontextrestored', this.handleContextRestored);
    const gl = this.gl;

    if (!this.contextLost) {
      for (const entry of this.rigCache) {
        this.releaseParts(entry.parts);
      }
      gl.bindVertexArray(null);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
      gl.deleteProgram(this.program);
    }
    this.rigCache = [];
    this.parts = [];
    this.partMap.clear();
    this.primaryBangsParts = [];
    this.lastBangsPartId = null;
    this.lashThroughParts = [];
    this.browParts = [];
    this.anchors = null;
    this.manifest = null;
    this.resetGlStateCache();
  }
}
