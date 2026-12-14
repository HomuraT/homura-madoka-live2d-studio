import type {
  CharacterId,
  CharacterPack,
  CharacterPackCopy,
  CharacterPropSpec,
  PackLocale,
  PropAttachAnchor,
} from './types';

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function asNonEmptyString(v: unknown, field: string): string {
  if (typeof v !== 'string' || v.trim().length === 0) {
    throw new Error(`Invalid character pack field "${field}"`);
  }
  return v;
}

function asNumber(v: unknown, field: string): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) {
    throw new Error(`Invalid character pack numeric field "${field}"`);
  }
  return v;
}

function parseCopy(raw: unknown, field: string): CharacterPackCopy {
  if (!isRecord(raw)) throw new Error(`Invalid i18n block "${field}"`);
  return {
    name: asNonEmptyString(raw.name, `${field}.name`),
    studioTitle: asNonEmptyString(raw.studioTitle, `${field}.studioTitle`),
    tagline: asNonEmptyString(raw.tagline, `${field}.tagline`),
    featureHint: asNonEmptyString(raw.featureHint, `${field}.featureHint`),
    keywords: asNonEmptyString(raw.keywords, `${field}.keywords`),
  };
}

const VALID_PROP_ANCHORS = new Set<PropAttachAnchor>([
  'head',
  'face',
  'head_float',
  'hand_R',
  'hand_L',
  'pose_arm_R',
  'pose_arm_L',
  'shoulder_R',
  'shoulder_L',
]);

function asOptionalStringList(value: unknown): readonly string[] | undefined {
  if (!Array.isArray(value)) return undefined;
  const list = value.filter((item): item is string => typeof item === 'string' && item.trim().length > 0);
  return list.length > 0 ? list : undefined;
}

function asOptionalNumberRecord(value: unknown): Readonly<Record<string, number>> | undefined {
  if (!isRecord(value)) return undefined;
  const out: Record<string, number> = {};
  let count = 0;
  for (const [k, v] of Object.entries(value)) {
    if (typeof v === 'number' && Number.isFinite(v)) {
      out[k] = v;
      count += 1;
    }
  }
  return count > 0 ? out : undefined;
}

function parsePropSpec(raw: unknown, field: string): CharacterPropSpec {
  if (!isRecord(raw)) throw new Error(`Invalid prop spec "${field}"`);
  const id = asNonEmptyString(raw.id, `${field}.id`);
  const icon = asNonEmptyString(raw.icon, `${field}.icon`);
  const attachRaw = asNonEmptyString(raw.attach, `${field}.attach`) as PropAttachAnchor;
  if (!VALID_PROP_ANCHORS.has(attachRaw)) {
    throw new Error(`Invalid prop attach "${attachRaw}" in ${field}`);
  }
  if (!isRecord(raw.label)) throw new Error(`Missing prop label in ${field}`);
  const label: Partial<Record<PackLocale, string>> & { 'zh-CN': string; en: string } = {
    'zh-CN': asNonEmptyString(raw.label['zh-CN'], `${field}.label.zh-CN`),
    en: asNonEmptyString(raw.label.en, `${field}.label.en`),
  };
  for (const loc of ['zh-TW', 'ja', 'ko'] as const) {
    if (typeof raw.label[loc] === 'string' && raw.label[loc].trim().length > 0) {
      label[loc] = raw.label[loc];
    }
  }
  const keywords = typeof raw.keywords === 'string' ? raw.keywords : id;
  const hidesParts = asOptionalStringList(raw.hidesParts);
  const alsoShowsParts = asOptionalStringList(raw.alsoShowsParts);
  const poseParams = asOptionalNumberRecord(raw.poseParams);
  return {
    id,
    icon,
    attach: attachRaw,
    label,
    keywords,
    ...(hidesParts ? { hidesParts } : {}),
    ...(alsoShowsParts ? { alsoShowsParts } : {}),
    ...(poseParams ? { poseParams } : {}),
  };
}

function parseCharacterPack(raw: unknown, sourcePath: string): CharacterPack {
  if (!isRecord(raw)) {
    throw new Error(`Character pack ${sourcePath} must export an object`);
  }
  if (raw.schema !== 1) {
    throw new Error(`Unsupported character pack schema in ${sourcePath}`);
  }
  const id = asNonEmptyString(raw.id, `${sourcePath}.id`) as CharacterId;
  const order = asNumber(raw.order, `${sourcePath}.order`);
  const accent = asNonEmptyString(raw.accent, `${sourcePath}.accent`);
  const assetBase = asNonEmptyString(raw.assetBase, `${sourcePath}.assetBase`).replace(/\/+$/, '');
  const rigFile = typeof raw.rig === 'string' && raw.rig.length > 0 ? raw.rig : 'rig.json';
  const license = typeof raw.license === 'string' ? raw.license : 'All Rights Reserved';

  if (!isRecord(raw.avatar) || !Array.isArray(raw.avatar.candidates) || raw.avatar.candidates.length === 0) {
    throw new Error(`Invalid avatar config in ${sourcePath}`);
  }
  const candidates = raw.avatar.candidates.map((c, i) => {
    const rel = asNonEmptyString(c, `${sourcePath}.avatar.candidates[${i}]`);
    return rel.startsWith('./') || rel.startsWith('/') ? rel : `${assetBase}/${rel}`;
  });
  const badgeStyle = raw.avatar.badgeStyle === 'icon' ? 'icon' : 'portrait';

  if (!isRecord(raw.render) || !isRecord(raw.render.bangsShadow)) {
    throw new Error(`Invalid render.bangsShadow config in ${sourcePath}`);
  }
  const bangsShadow = {
    alpha: asNumber(raw.render.bangsShadow.alpha, `${sourcePath}.render.bangsShadow.alpha`),
    offsetY: asNumber(raw.render.bangsShadow.offsetY, `${sourcePath}.render.bangsShadow.offsetY`),
  };

  if (!isRecord(raw.i18n)) {
    throw new Error(`Missing i18n map in ${sourcePath}`);
  }
  const i18n: Partial<Record<PackLocale, CharacterPackCopy>> & {
    'zh-CN': CharacterPackCopy;
    en: CharacterPackCopy;
  } = {
    'zh-CN': parseCopy(raw.i18n['zh-CN'], `${sourcePath}.i18n.zh-CN`),
    en: parseCopy(raw.i18n.en, `${sourcePath}.i18n.en`),
  };
  for (const loc of ['zh-TW', 'ja', 'ko'] as const) {
    if (raw.i18n[loc] !== undefined) {
      i18n[loc] = parseCopy(raw.i18n[loc], `${sourcePath}.i18n.${loc}`);
    }
  }

  const props: CharacterPropSpec[] = Array.isArray(raw.props)
    ? raw.props.map((item, idx) => parsePropSpec(item, `${sourcePath}.props[${idx}]`))
    : [];

  return {
    schema: 1,
    id,
    order,
    accent,
    assetBase,
    rigUrl: `${assetBase}/${rigFile}`,
    avatar: { candidates, badgeStyle },
    render: { bangsShadow },
    props,
    license,
    i18n,
  };
}

const rawPackModules = import.meta.glob('./*/pack.json', {
  eager: true,
  import: 'default',
});

const parsedPacks: CharacterPack[] = Object.entries(rawPackModules)
  .map(([path, mod]) => parseCharacterPack(mod, path))
  .sort((a, b) => a.order - b.order || a.id.localeCompare(b.id));

if (parsedPacks.length === 0) {
  throw new Error('No character packs found under src/characters/*/pack.json');
}

/** Vite inlines this at build time. Unset / any value other than true|1 hides Dafeiyu. */
function envFlagEnabled(value: string | boolean | undefined): boolean {
  return value === true || value === 'true' || value === '1';
}

function isPackEnabled(pack: CharacterPack): boolean {
  if (pack.id === 'dafeiyu') {
    return envFlagEnabled(import.meta.env.VITE_SHOW_DAFEIYU);
  }
  return true;
}

const visiblePacks = parsedPacks.filter(isPackEnabled);
if (visiblePacks.length === 0) {
  throw new Error('All character packs are disabled by environment flags');
}

const packById = new Map<CharacterId, CharacterPack>();
for (const pack of visiblePacks) {
  if (packById.has(pack.id)) {
    throw new Error(`Duplicate character pack id "${pack.id}"`);
  }
  packById.set(pack.id, pack);
}

export const CHARACTER_PACKS: readonly CharacterPack[] = visiblePacks;
export const DEFAULT_CHARACTER_ID: CharacterId = visiblePacks[0].id;

export function findCharacterPack(rawId: string | undefined): CharacterPack | undefined {
  if (!rawId) return undefined;
  return packById.get(rawId as CharacterId);
}

export function getCharacterPack(id: CharacterId): CharacterPack {
  const found = packById.get(id);
  if (!found) {
    throw new Error(`Unknown character pack id: ${id}`);
  }
  return found;
}

export function getNextCharacterId(current: CharacterId): CharacterId {
  const idx = visiblePacks.findIndex((p) => p.id === current);
  return visiblePacks[(idx + 1) % visiblePacks.length].id;
}

export function resolvePackCopy(pack: CharacterPack, locale: PackLocale): CharacterPackCopy {
  return pack.i18n[locale] ?? pack.i18n.en ?? pack.i18n['zh-CN'];
}

export function resolvePropLabel(prop: CharacterPropSpec, locale: PackLocale): string {
  return prop.label[locale] ?? prop.label.en ?? prop.label['zh-CN'];
}
