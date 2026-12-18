/** Run a synchronous loop over `items` in chunks, yielding to the UI between chunks. */
export async function runChunked<T>(
  items: number,
  chunk: number,
  fn: (i: number) => T,
  onProgress?: (done: number, total: number) => void,
): Promise<T[]> {
  const out: T[] = []
  for (let i = 0; i < items; i++) {
    out.push(fn(i))
    if ((i + 1) % chunk === 0) {
      onProgress?.(i + 1, items)
      await new Promise((r) => setTimeout(r, 0))
    }
  }
  onProgress?.(items, items)
  return out
}
