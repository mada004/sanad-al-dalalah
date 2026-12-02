// Frontend mock adapter only. Keep the agreed response fields unchanged.
// The current mock suggestions include editorial instructions; extract wording
// only for known mock formats, never infer religious content or a new ruling.
export function getImprovement(claim) {
  const suggestion = claim.suggestion?.trim();
  if (!suggestion || suggestion.startsWith('يمكن إبقاء الصياغة:')) return null;
  const marker = 'ويمكن الاكتفاء بعبارة:';
  return suggestion.includes(marker)
    ? suggestion.split(marker)[1].trim()
    : suggestion;
}

const TRAILING_PUNCTUATION = /[.!?؟،,؛;:]+$/;

// Keep the sentence's own closing punctuation when the evidence passage has none.
function withClaimPunctuation(claimText, suggestion) {
  const ending = claimText.trim().match(TRAILING_PUNCTUATION);
  return ending && !TRAILING_PUNCTUATION.test(suggestion) ? suggestion + ending[0] : suggestion;
}

// Replace only each accepted claim's replace_target, inside the first unchanged
// occurrence of the visitor's own sentence (original_text). Questions have no target
// and are never rewritten. Every part the visitor did not accept stays as written.
export function buildImprovedContent(original, claims, decisions) {
  let parts = [{ text: original, changed: false }];
  let applied = 0;
  let unmatched = 0;
  claims.forEach((claim, index) => {
    const suggestion = getImprovement(claim);
    if (decisions[index] !== 'improved' || !suggestion) return;
    const context = claim.original_text || claim.claim;
    const target = claim.replace_target === undefined ? context : claim.replace_target;
    const offset = target && context ? context.indexOf(target) : -1;
    const position = offset < 0 ? -1 : parts.findIndex((part) => !part.changed && part.text.includes(context));
    if (position < 0) {
      unmatched += 1;
      return;
    }
    const { text } = parts[position];
    const start = text.indexOf(context) + offset;
    parts = [
      ...parts.slice(0, position),
      { text: text.slice(0, start), changed: false },
      { text: withClaimPunctuation(target, suggestion), changed: true },
      { text: text.slice(start + target.length), changed: false },
      ...parts.slice(position + 1),
    ].filter((part) => part.text);
    applied += 1;
  });
  return { parts, text: parts.map((part) => part.text).join(''), applied, unmatched };
}
