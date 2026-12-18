export const fmtMs = (x: number): string => (x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2)) + ' ms'
export const fmtPct = (x: number, digits = 1): string => (100 * x).toFixed(digits) + '%'
export const fmtMb = (b: number): string => (b / 1e6).toFixed(1) + ' MB'
export const fmtX = (x: number): string => (x >= 10 ? x.toFixed(1) : x.toFixed(2)) + '×'
