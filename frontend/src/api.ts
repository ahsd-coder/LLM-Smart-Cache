const BASE = '/api'

function getSettings(): { redisUrl: string; apiKey: string; model: string } {
  return {
    redisUrl: localStorage.getItem('redisvl_redis_url') || 'redis://localhost:6379',
    apiKey: localStorage.getItem('redisvl_api_key') || '',
    model: localStorage.getItem('redisvl_model') || 'deepseek-chat',
  }
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...options?.headers },
    ...options,
  })
  if (!res.ok) {
    const detail = await res.text()
    throw new Error(detail || res.statusText)
  }
  return res.json()
}

// ---- Index ----
export const indexApi = {
  list: () => request<{ indexes: { name: string; num_docs: number }[] }>(
    `/index/list?redis_url=${encodeURIComponent(getSettings().redisUrl)}`,
  ),
  status: (indexName: string) => request<any>(
    `/index/status?redis_url=${encodeURIComponent(getSettings().redisUrl)}&index_name=${encodeURIComponent(indexName)}`,
  ),
  create: (indexName: string, prefix: string, vectorDims: number) =>
    request<any>('/index/create', {
      method: 'POST',
      body: JSON.stringify({
        redis_url: getSettings().redisUrl,
        index_name: indexName,
        prefix,
        vector_dims: vectorDims,
      }),
    }),
  drop: (indexName: string) =>
    request<any>(
      `/index/drop?redis_url=${encodeURIComponent(getSettings().redisUrl)}&index_name=${encodeURIComponent(indexName)}`,
      { method: 'DELETE' },
    ),
}

// ---- Data ----
export const dataApi = {
  load: (indexName: string) =>
    request<any>('/data/load', {
      method: 'POST',
      body: JSON.stringify({ redis_url: getSettings().redisUrl, index_name: indexName }),
    }),
  add: (indexName: string, title: string, genre: string, year: number, rating: number) =>
    request<any>('/data/add', {
      method: 'POST',
      body: JSON.stringify({ redis_url: getSettings().redisUrl, index_name: indexName, title, genre, year, rating }),
    }),
  list: (indexName: string) =>
    request<any>(`/data/list?redis_url=${encodeURIComponent(getSettings().redisUrl)}&index_name=${encodeURIComponent(indexName)}`),
}

// ---- Search ----
export const searchApi = {
  search: (query: string, topK = 5, indexName = 'demo-movie-idx') =>
    request<any>('/search/', {
      method: 'POST',
      body: JSON.stringify({ redis_url: getSettings().redisUrl, index_name: indexName, query, top_k: topK }),
    }),
}

// ---- Cache ----
export const cacheApi = {
  direct: (prompt: string) =>
    request<any>('/cache/llm-direct', {
      method: 'POST',
      body: JSON.stringify({
        redis_url: getSettings().redisUrl,
        prompt,
        api_key: getSettings().apiKey,
        model: getSettings().model,
      }),
    }),
  exact: (prompt: string) =>
    request<any>('/cache/exact', {
      method: 'POST',
      body: JSON.stringify({
        redis_url: getSettings().redisUrl,
        prompt,
        api_key: getSettings().apiKey,
        model: getSettings().model,
      }),
    }),
  semantic: (prompt: string) =>
    request<any>('/cache/semantic', {
      method: 'POST',
      body: JSON.stringify({
        redis_url: getSettings().redisUrl,
        prompt,
        api_key: getSettings().apiKey,
        model: getSettings().model,
      }),
    }),
  clear: () =>
    request<any>('/cache/clear', {
      method: 'POST',
      body: JSON.stringify({
        redis_url: getSettings().redisUrl,
        prompt: '',
        api_key: getSettings().apiKey,
        model: getSettings().model,
      }),
    }),
}

// ---- Settings ----
export const settingsApi = {
  testRedis: (redisUrl: string) =>
    request<any>(`/settings/test-redis?redis_url=${encodeURIComponent(redisUrl)}`),
  testLLM: (apiKey: string, model: string) =>
    request<any>(`/settings/test-llm?api_key=${encodeURIComponent(apiKey)}&model=${encodeURIComponent(model)}`),
}

export { getSettings }
