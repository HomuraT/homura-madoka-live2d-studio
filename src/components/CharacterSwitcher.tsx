import React from 'react';
import {
  CHARACTER_PACKS,
  resolvePackCopy,
} from '../characters/registry';
import type { CharacterId } from '../characters/types';
import { useI18n } from '../i18n/translations';

interface CharacterSwitcherProps {
  activeCharacterId: CharacterId;
  onSelectCharacter: (id: CharacterId) => void;
  compact?: boolean;
  loading?: boolean;
}

export const CharacterSwitcher: React.FC<CharacterSwitcherProps> = React.memo(
  ({ activeCharacterId, onSelectCharacter, compact = false, loading = false }) => {
    const { locale, t } = useI18n();
    if (CHARACTER_PACKS.length <= 1) return null;

    return (
      <div
        role="radiogroup"
        aria-label={t.switchCharacter}
        className="inline-flex items-center p-0.5 rounded-full gap-0.5 shrink-0"
        style={{
          background: 'var(--md-sys-color-surface-container-high)',
          border: '1px solid var(--md-sys-color-outline-variant)',
        }}
      >
        {CHARACTER_PACKS.map((pack) => {
          const active = pack.id === activeCharacterId;
          const copy = resolvePackCopy(pack, locale);

          return (
            <button
              key={pack.id}
              type="button"
              role="radio"
              aria-checked={active}
              onClick={() => {
                if (!active) onSelectCharacter(pack.id);
              }}
              title={copy.tagline}
              className={`md3-interactive relative flex items-center rounded-full font-medium cursor-pointer whitespace-nowrap ${
                compact ? 'h-7 px-2 gap-1 text-[11px]' : 'h-7.5 px-2.5 gap-1.5 text-[11.5px]'
              }`}
              style={{
                background: active ? 'var(--md-sys-color-surface-container-lowest)' : 'transparent',
                color: active
                  ? 'var(--md-sys-color-on-surface)'
                  : 'var(--md-sys-color-on-surface-variant)',
                boxShadow: active ? 'var(--hig-shadow-sm)' : 'none',
              }}
            >
              <span className="font-semibold">{copy.name}</span>
              {active && loading && (
                <span
                  className="w-2.5 h-2.5 rounded-full border-[1.5px] border-t-transparent animate-spin shrink-0"
                  style={{ borderColor: `${pack.accent} transparent ${pack.accent} ${pack.accent}` }}
                />
              )}
            </button>
          );
        })}
      </div>
    );
  }
);
