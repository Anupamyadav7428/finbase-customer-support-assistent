export function getChatApiUrl(configuredBaseUrl?: string): string {
  const trimmedBaseUrl = configuredBaseUrl?.trim().replace(/\/+$/, '')
  const baseUrl = trimmedBaseUrl
    ? /^https?:\/\//i.test(trimmedBaseUrl)
      ? trimmedBaseUrl.replace(/\/api$/i, '')
      : trimmedBaseUrl
    : '/api'

  return `${baseUrl}/chat/ask`
}
