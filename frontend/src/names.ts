export const setName = (strategy: string, state: string, meta: any) => {
  const S = meta.strategies
  if (strategy === 'base_topdecile') return 'Benchmark: top-decile momentum'
  if (strategy === 'base_52wh') return 'Benchmark: 52-week-high momentum'
  if (strategy === 'confluence2') return 'Confluence (≥2 strategies)'
  if (strategy.startsWith('random|')) { const b = strategy.split('|')[1]; return `Random, matched to ${S[b]?.short ?? b} ${state}` }
  if (strategy.includes('+')) return strategy.split('+').map(x => S[x]?.short ?? x).join(' + ')
  return `${S[strategy]?.short ?? strategy} · ${state}`
}
export const isBaseline = (s: string) => s.startsWith('base_') || s.startsWith('random|')
