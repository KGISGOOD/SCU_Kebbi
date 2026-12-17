'use client';

import AvatarScene from './AvatarScene';
import type { CharacterConfig, CharacterLoadPhase, ProfessorId } from '@/src/config/character';
import type { AvatarState } from '@/src/types/assistant';

const stateLabels: Record<AvatarState, string> = { idle: '準備就緒', listening: '正在聆聽', thinking: '正在思考', speaking: '正在回答' };

type AvatarProps = {
  state: AvatarState;
  character: CharacterConfig;
  toolsOpen?: boolean;
  onPhaseChange: (id: ProfessorId, phase: CharacterLoadPhase) => void;
};

export default function Avatar({ state, character, toolsOpen = false, onPhaseChange }: AvatarProps) {
  return (
    <section className={`avatar avatar--3d avatar--${state}`} aria-label={`${character.name}：${stateLabels[state]}`}>
      <AvatarScene key={character.id} character={character} state={state} toolsOpen={toolsOpen} onPhaseChange={onPhaseChange} />
      {state !== 'idle' && <span className="avatar__state-label"><i />{stateLabels[state]}</span>}
    </section>
  );
}
