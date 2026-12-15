export function retryable(error: unknown) {
  if (error instanceof TypeError) return true
  if (!(error instanceof Error) || !("status" in error) || typeof error.status !== "number") return false
  return error.status === 408 || error.status === 429 || error.status >= 500
}

/** Safe for status reads only. The caller submits the potentially mutating request once. */
export async function pollWithRetry<T>(
  read: () => Promise<T>,
  active: () => boolean,
  wait: (ms: number) => Promise<void>,
  notify: (trying: boolean) => void,
): Promise<T | undefined> {
  for (let failures = 0; active(); failures++) {
    try {
      const result = await read()
      if (!active()) return
      notify(false)
      return result
    } catch (error) {
      if (!active()) return
      if (!retryable(error) || failures >= 4) {
        notify(false)
        throw error
      }
      notify(true)
      await wait(250 * 2 ** failures)
    }
  }
}
