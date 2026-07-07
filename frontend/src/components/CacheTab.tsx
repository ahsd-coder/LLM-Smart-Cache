import { useState } from 'react'
import { Send, Trash2, Clock, CheckCircle, XCircle, BarChart3 } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts'
import { cacheApi } from '../api'

interface CallResult {
  method: string
  label: string
  response: string
  latencyMs: number
  hit: boolean
  model: string
  error?: string
}

interface Stats {
  count: number
  totalMs: number
  avgMs: number
  minMs: number
  maxMs: number
  hits: number
  misses: number
}

function emptyStats(): Stats {
  return { count: 0, totalMs: 0, avgMs: 0, minMs: Infinity, maxMs: 0, hits: 0, misses: 0 }
}

function updateStats(prev: Stats, result: CallResult): Stats {
  const count = prev.count + 1
  const totalMs = prev.totalMs + result.latencyMs
  return {
    count,
    totalMs,
    avgMs: Math.round(totalMs / count),
    minMs: Math.min(prev.minMs, result.latencyMs),
    maxMs: Math.max(prev.maxMs, result.latencyMs),
    hits: prev.hits + (result.hit ? 1 : 0),
    misses: prev.misses + (result.hit ? 0 : 1),
  }
}

export default function CacheTab() {
  const [prompt, setPrompt] = useState('用一句话解释什么是 Redis 向量数据库')
  const [running, setRunning] = useState(false)
  const [busyColumn, setBusyColumn] = useState<string | null>(null)
  const [directResult, setDirectResult] = useState<CallResult | null>(null)
  const [exactResult, setExactResult] = useState<CallResult | null>(null)
  const [semanticResult, setSemanticResult] = useState<CallResult | null>(null)
  const [directStats, setDirectStats] = useState<Stats>(emptyStats())
  const [exactStats, setExactStats] = useState<Stats>(emptyStats())
  const [semanticStats, setSemanticStats] = useState<Stats>(emptyStats())
  const [rounds, setRounds] = useState<number>(1)

  const runOneRound = async () => {
    if (!prompt.trim()) return
    setRunning(true)

    // Direct call
    setBusyColumn('direct')
    try {
      const r = await cacheApi.direct(prompt)
      const result: CallResult = {
        method: 'direct',
        label: '直接调用',
        response: r.response,
        latencyMs: r.latency_ms,
        hit: false,
        model: r.model,
      }
      setDirectResult(result)
      setDirectStats((s) => updateStats(s, result))
    } catch (e: any) {
      setDirectResult({ method: 'direct', label: '直接调用', response: '', latencyMs: 0, hit: false, model: '', error: e.message })
    }
    setBusyColumn(null)

    // Exact cache
    setBusyColumn('exact')
    try {
      const r = await cacheApi.exact(prompt)
      const result: CallResult = {
        method: 'exact',
        label: 'Exact Cache',
        response: r.response,
        latencyMs: r.latency_ms,
        hit: r.hit,
        model: r.model,
      }
      setExactResult(result)
      setExactStats((s) => updateStats(s, result))
    } catch (e: any) {
      setExactResult({ method: 'exact', label: 'Exact Cache', response: '', latencyMs: 0, hit: false, model: '', error: e.message })
    }
    setBusyColumn(null)

    // Semantic cache
    setBusyColumn('semantic')
    try {
      const r = await cacheApi.semantic(prompt)
      const result: CallResult = {
        method: 'semantic',
        label: 'Semantic Cache',
        response: r.response,
        latencyMs: r.latency_ms,
        hit: r.hit,
        model: r.model,
      }
      setSemanticResult(result)
      setSemanticStats((s) => updateStats(s, result))
    } catch (e: any) {
      setSemanticResult({ method: 'semantic', label: 'Semantic Cache', response: '', latencyMs: 0, hit: false, model: '', error: e.message })
    }
    setBusyColumn(null)

    setRunning(false)
  }

  const runMultipleRounds = async () => {
    for (let i = 0; i < rounds; i++) {
      await runOneRound()
    }
  }

  const handleClearAll = async () => {
    setDirectResult(null)
    setExactResult(null)
    setSemanticResult(null)
    setDirectStats(emptyStats())
    setExactStats(emptyStats())
    setSemanticStats(emptyStats())
    try {
      await cacheApi.clear()
    } catch {}
  }

  const chartData = [
    { name: '直接调用', ms: directStats.avgMs || (directResult?.latencyMs || 0) },
    { name: 'Exact Cache', ms: exactStats.avgMs || (exactResult?.latencyMs || 0) },
    { name: 'Semantic Cache', ms: semanticStats.avgMs || (semanticResult?.latencyMs || 0) },
  ]

  const ResultCard = ({ result, stats, busy }: { result: CallResult | null; stats: Stats; busy: boolean }) => (
    <div className={`result-card ${busy ? 'busy' : ''}`}>
      <h3>{result?.label || '—'}</h3>

      {/* Latency display */}
      <div className="latency-display">
        <Clock size={20} />
        <span className="latency-value">
          {result ? `${result.latencyMs.toFixed(0)} ms` : '—'}
        </span>
        {result && !result.error && (
          result.hit
            ? <span className="badge hit"><CheckCircle size={14} /> Cache Hit</span>
            : <span className="badge miss"><XCircle size={14} /> Miss</span>
        )}
        {result?.error && <span className="badge error">❌ {result.error.slice(0, 40)}</span>}
      </div>

      {/* Response preview */}
      <div className="response-preview">
        {result?.response ? result.response.slice(0, 300) + (result.response.length > 300 ? '...' : '') : '—'}
      </div>

      {/* Stats */}
      {stats.count > 0 && (
        <div className="stats-mini">
          <span>平均: {stats.avgMs}ms</span>
          <span>最快: {stats.minMs === Infinity ? '—' : stats.minMs + 'ms'}</span>
          <span>最慢: {stats.maxMs || '—'}ms</span>
          <span>命中率: {stats.count > 0 ? Math.round((stats.hits / stats.count) * 100) : 0}%</span>
        </div>
      )}

      {busy && <div className="spinner"></div>}
    </div>
  )

  return (
    <div className="tab-content">
      {/* Prompt Input */}
      <section className="card">
        <h2>LLM 缓存速度对比</h2>
        <div className="search-row">
          <input
            type="text"
            className="input"
            placeholder="输入 prompt..."
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
          />
          <input
            type="number"
            className="input input-narrow"
            min={1}
            max={20}
            value={rounds}
            onChange={(e) => setRounds(parseInt(e.target.value) || 1)}
            title="执行轮数"
          />
          <button className="btn btn-primary" onClick={runMultipleRounds} disabled={running}>
            <Send size={16} /> 运行 ({rounds}轮)
          </button>
          <button className="btn btn-secondary" onClick={handleClearAll}>
            <Trash2 size={16} /> 清除
          </button>
        </div>
        <p className="hint">第1轮：全部 Miss → 调用 LLM → 存入缓存。后续轮：Exact Cache 命中，Semantic Cache 语义匹配。</p>
      </section>

      {/* Three columns */}
      <div className="three-cols">
        <ResultCard result={directResult} stats={directStats} busy={busyColumn === 'direct'} />
        <ResultCard result={exactResult} stats={exactStats} busy={busyColumn === 'exact'} />
        <ResultCard result={semanticResult} stats={semanticStats} busy={busyColumn === 'semantic'} />
      </div>

      {/* Chart */}
      {chartData.some((d) => d.ms > 0) && (
        <section className="card">
          <h2><BarChart3 size={18} /> 平均延迟对比 (ms)</h2>
          <div className="chart-wrap">
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={chartData} barSize={80}>
                <CartesianGrid strokeDasharray="3 3" stroke="#333" />
                <XAxis dataKey="name" stroke="#888" />
                <YAxis stroke="#888" />
                <Tooltip
                  contentStyle={{ background: '#1e1e2e', border: '1px solid #444', borderRadius: 8 }}
                  labelStyle={{ color: '#ccc' }}
                />
                <Bar dataKey="ms" fill="#DC382D" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}
    </div>
  )
}
