import { useState } from 'react'
import { Save, Plug, CheckCircle, XCircle } from 'lucide-react'
import { settingsApi, getSettings } from '../api'

export default function SettingsTab() {
  const [redisUrl, setRedisUrl] = useState(getSettings().redisUrl)
  const [apiKey, setApiKey] = useState(getSettings().apiKey)
  const [model, setModel] = useState(getSettings().model)
  const [redisStatus, setRedisStatus] = useState<'idle' | 'ok' | 'fail'>('idle')
  const [llmStatus, setLlmStatus] = useState<'idle' | 'ok' | 'fail'>('idle')

  const handleSave = () => {
    localStorage.setItem('redisvl_redis_url', redisUrl)
    localStorage.setItem('redisvl_api_key', apiKey)
    localStorage.setItem('redisvl_model', model)
  }

  const handleTestRedis = async () => {
    setRedisStatus('idle')
    try {
      await settingsApi.testRedis(redisUrl)
      setRedisStatus('ok')
    } catch {
      setRedisStatus('fail')
    }
  }

  const handleTestLLM = async () => {
    setLlmStatus('idle')
    try {
      await settingsApi.testLLM(apiKey, model)
      setLlmStatus('ok')
    } catch {
      setLlmStatus('fail')
    }
  }

  return (
    <div className="tab-content">
      <section className="card">
        <h2>Redis 连接</h2>
        <div className="search-row">
          <input
            type="text"
            className="input"
            placeholder="Redis URL"
            value={redisUrl}
            onChange={(e) => setRedisUrl(e.target.value)}
          />
          <button className="btn btn-secondary" onClick={handleTestRedis}>
            <Plug size={16} /> 测试
          </button>
          {redisStatus === 'ok' && <span className="badge hit"><CheckCircle size={14} /> 连接成功</span>}
          {redisStatus === 'fail' && <span className="badge error"><XCircle size={14} /> 连接失败</span>}
        </div>
      </section>

      <section className="card">
        <h2>DeepSeek API</h2>
        <div className="search-row">
          <input
            type="password"
            className="input"
            placeholder="DeepSeek API Key"
            value={apiKey}
            onChange={(e) => setApiKey(e.target.value)}
          />
          <input
            type="text"
            className="input input-narrow"
            placeholder="模型"
            value={model}
            onChange={(e) => setModel(e.target.value)}
          />
          <button className="btn btn-secondary" onClick={handleTestLLM}>
            <Plug size={16} /> 测试
          </button>
          {llmStatus === 'ok' && <span className="badge hit"><CheckCircle size={14} /> 连接成功</span>}
          {llmStatus === 'fail' && <span className="badge error"><XCircle size={14} /> 连接失败</span>}
        </div>
      </section>

      <section className="card">
        <button className="btn btn-primary" onClick={handleSave}>
          <Save size={16} /> 保存设置
        </button>
        <p className="hint">设置保存在浏览器 localStorage 中，每次请求自动附带。</p>
      </section>
    </div>
  )
}
