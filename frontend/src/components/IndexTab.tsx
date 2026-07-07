import { useState, useEffect, useCallback } from 'react'
import { Play, Trash2, Search, RefreshCw, Upload, Plus, ChevronDown } from 'lucide-react'
import { indexApi, dataApi, searchApi } from '../api'

type IndexInfo = { name: string; num_docs: number; prefix?: string }
type IndexStatus = { exists: boolean; name: string; storage_type: string; prefix: string; num_docs: number; fields: string[] } | null
type Movie = Record<string, any>
type SearchResult = Record<string, any>

export default function IndexTab() {
  // ---- state ----
  const [indexes, setIndexes] = useState<IndexInfo[]>([])
  const [selectedIndex, setSelectedIndex] = useState('')
  const [status, setStatus] = useState<IndexStatus>(null)
  const [movies, setMovies] = useState<Movie[]>([])
  const [searchQuery, setSearchQuery] = useState('')
  const [searchResults, setSearchResults] = useState<SearchResult[]>([])
  const [loading, setLoading] = useState('')

  // New index form
  const [showForm, setShowForm] = useState(false)
  const [newName, setNewName] = useState('')
  const [newPrefix, setNewPrefix] = useState('doc')
  const [newDims, setNewDims] = useState(4)

  // Add record form
  const [showAddForm, setShowAddForm] = useState(false)
  const [recTitle, setRecTitle] = useState('')
  const [recGenre, setRecGenre] = useState('')
  const [recYear, setRecYear] = useState(2024)
  const [recRating, setRecRating] = useState(5.0)

  // ---- helpers ----

  const loadIndexes = useCallback(async () => {
    try {
      const data = await indexApi.list()
      setIndexes(data.indexes || [])
    } catch {}
  }, [])

  const refreshStatus = useCallback(async () => {
    if (!selectedIndex) return
    setLoading('status')
    try {
      const s = await indexApi.status(selectedIndex)
      setStatus(s)
    } catch {
      setStatus(null)
    }
    setLoading('')
  }, [selectedIndex])

  // bootstrap
  useEffect(() => {
    loadIndexes()
  }, [loadIndexes])

  // when indexes load, auto-select first non-cache index
  useEffect(() => {
    if (indexes.length > 0 && !selectedIndex) {
      const first = indexes.find((i) => !i.name.includes('cache'))
      const pick = first || indexes[0]
      setSelectedIndex(pick.name)
    }
  }, [indexes, selectedIndex])

  // when selectedIndex changes, refresh
  useEffect(() => {
    if (selectedIndex) {
      refreshStatus()
      setMovies([])
      setSearchResults([])
    }
  }, [selectedIndex, refreshStatus])

  // ---- handlers ----

  const handleCreate = async () => {
    if (!newName.trim()) { alert('请输入索引名称'); return }
    setLoading('create')
    try {
      const result = await indexApi.create(newName, newPrefix, newDims)
      if (result.status === 'exists') {
        alert(`索引 "${newName}" 已存在`)
      }
      setShowForm(false)
      setNewName('')
      await loadIndexes()
      setSelectedIndex(newName)
    } catch (e: any) {
      alert('创建失败: ' + e.message)
    }
    setLoading('')
  }

  const handleDrop = async () => {
    if (!confirm(`确认删除索引 "${selectedIndex}"？此操作不可撤销。`)) return
    setLoading('drop')
    try {
      await indexApi.drop(selectedIndex)
      await loadIndexes()
      setMovies([])
      setSearchResults([])
      setSelectedIndex('')
    } catch (e: any) {
      alert('删除失败: ' + e.message)
    }
    setLoading('')
  }

  const handleLoadData = async () => {
    setLoading('load')
    try {
      await dataApi.load(selectedIndex)
      const d = await dataApi.list(selectedIndex)
      setMovies(d.data || [])
    } catch (e: any) {
      alert('加载数据失败: ' + e.message)
    }
    setLoading('')
  }

  const handleList = async () => {
    setLoading('list')
    try {
      const d = await dataApi.list(selectedIndex)
      setMovies(d.data || [])
    } catch (e: any) {
      alert('获取数据失败: ' + e.message)
    }
    setLoading('')
  }

  const handleAddRecord = async () => {
    if (!recTitle.trim()) { alert('请输入标题'); return }
    setLoading('add')
    try {
      await dataApi.add(selectedIndex, recTitle, recGenre, recYear, recRating)
      setRecTitle('')
      setRecGenre('')
      setRecYear(2024)
      setRecRating(5.0)
      // Refresh data
      const d = await dataApi.list(selectedIndex)
      setMovies(d.data || [])
      await refreshStatus()
    } catch (e: any) {
      alert('添加失败: ' + e.message)
    }
    setLoading('')
  }

  const handleSearch = async () => {
    if (!searchQuery.trim()) return
    setLoading('search')
    try {
      const r = await searchApi.search(searchQuery, 5, selectedIndex)
      setSearchResults(r.results || [])
    } catch (e: any) {
      alert('搜索失败: ' + e.message)
    }
    setLoading('')
  }

  const vectorDims = 4  // default — demo schema always 4

  return (
    <div className="tab-content">
      {/* Index Selector */}
      <section className="card">
        <h2>索引管理</h2>

        <div className="index-selector">
          <div className="select-wrap">
            <select
              className="select"
              value={selectedIndex}
              onChange={(e) => setSelectedIndex(e.target.value)}
            >
              <option value="" disabled>选择索引…</option>
              {indexes.map((idx) => (
                <option key={idx.name} value={idx.name}>
                  {idx.name} ({idx.num_docs} docs)
                </option>
              ))}
            </select>
            <ChevronDown size={16} className="select-arrow" />
          </div>

          <button className="btn btn-primary" onClick={() => setShowForm(!showForm)}>
            <Plus size={16} /> 新建索引
          </button>

          {selectedIndex && (
            <>
              <button className="btn btn-danger" onClick={handleDrop} disabled={loading === 'drop'}>
                <Trash2 size={16} /> 删除
              </button>
              <button className="btn btn-secondary" onClick={refreshStatus} disabled={loading === 'status'}>
                <RefreshCw size={16} /> 刷新
              </button>
            </>
          )}
        </div>

        {/* New index form */}
        {showForm && (
          <div className="new-index-form">
            <input
              className="input"
              placeholder="索引名称 (如 my-search-idx)"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
            />
            <input
              className="input input-narrow"
              placeholder="前缀"
              value={newPrefix}
              onChange={(e) => setNewPrefix(e.target.value)}
            />
            <input
              className="input input-narrow"
              type="number"
              min={1}
              max={4096}
              placeholder="向量维度"
              value={newDims}
              onChange={(e) => setNewDims(parseInt(e.target.value) || 4)}
            />
            <button className="btn btn-primary" onClick={handleCreate} disabled={loading === 'create'}>
              {loading === 'create' ? '创建中…' : '确认创建'}
            </button>
            <button className="btn btn-secondary" onClick={() => setShowForm(false)}>
              取消
            </button>
          </div>
        )}
      </section>

      {/* Index Status */}
      {selectedIndex && (
        <section className="card">
          <h2>索引状态</h2>
          <div className="status-bar">
            <span className={`status-badge ${status?.exists ? 'ok' : 'off'}`}>
              {status?.exists ? '● 已创建' : '○ 未创建'}
            </span>
            {status?.name && <span className="status-name">{status.name}</span>}
            {status?.num_docs !== undefined && (
              <span className="status-name">| {status.num_docs} 条数据</span>
            )}
          </div>

          {status?.exists && (
            <div className="btn-row">
              <button className="btn btn-secondary" onClick={handleLoadData} disabled={loading === 'load'}>
                <Upload size={16} /> {loading === 'load' ? '加载中...' : '加载示例数据'}
              </button>
              <button className="btn btn-secondary" onClick={handleList} disabled={loading === 'list'}>
                <RefreshCw size={16} /> 刷新列表
              </button>
              <button className="btn btn-primary" onClick={() => setShowAddForm(!showAddForm)}>
                <Plus size={16} /> 添加记录
              </button>
            </div>
          )}

          {/* Add record form */}
          {showAddForm && status?.exists && (
            <div className="new-index-form" style={{ marginTop: 14 }}>
              <input className="input" placeholder="标题 *" value={recTitle}
                     onChange={e => setRecTitle(e.target.value)} />
              <input className="input" placeholder="类型 (如 sci-fi)" value={recGenre}
                     onChange={e => setRecGenre(e.target.value)} />
              <input className="input input-narrow" type="number" placeholder="年份" value={recYear}
                     onChange={e => setRecYear(parseInt(e.target.value) || 2024)} />
              <input className="input input-narrow" type="number" step="0.1" placeholder="评分" value={recRating}
                     onChange={e => setRecRating(parseFloat(e.target.value) || 0)} />
              <button className="btn btn-primary" onClick={handleAddRecord} disabled={loading === 'add'}>
                {loading === 'add' ? '添加中…' : '确认添加'}
              </button>
              <button className="btn btn-secondary" onClick={() => setShowAddForm(false)}>取消</button>
            </div>
          )}
        </section>
      )}

      {/* Search */}
      {status?.exists && (
        <section className="card">
          <h2>向量搜索</h2>
          <div className="search-row">
            <input
              type="text"
              className="input"
              placeholder="输入搜索词（如 sci-fi, crime, action）"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handleSearch()}
            />
            <button className="btn btn-primary" onClick={handleSearch} disabled={loading === 'search'}>
              <Search size={16} /> 搜索
            </button>
          </div>

          {searchResults.length > 0 && (
            <div className="results-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    {Object.keys(searchResults[0]).map((k) => (
                      <th key={k}>{k}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {searchResults.map((r, i) => (
                    <tr key={i}>
                      {Object.entries(r).map(([k, v]) => (
                        k === 'score'
                          ? <td key={k} className="score-cell">{String(v)}</td>
                          : k === 'genre'
                            ? <td key={k}><span className="tag">{String(v)}</span></td>
                            : <td key={k}>{String(v)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {searchResults.length === 0 && loading !== 'search' && (
            <p className="hint">输入搜索词查看向量相似度搜索结果</p>
          )}
        </section>
      )}

      {/* Data Table */}
      {movies.length > 0 && (
        <section className="card">
          <h2>数据列表 ({movies.length})</h2>
          <div className="results-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  {Object.keys(movies[0])
                    .filter((k) => k !== 'embedding' && k !== 'key')
                    .map((k) => <th key={k}>{k}</th>)}
                </tr>
              </thead>
              <tbody>
                {movies.map((m, i) => (
                  <tr key={i}>
                    {Object.entries(m)
                      .filter(([k]) => k !== 'embedding' && k !== 'key')
                      .map(([k, v]) => (
                        k === 'genre'
                          ? <td key={k}><span className="tag">{String(v)}</span></td>
                          : <td key={k}>{String(v)}</td>
                      ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  )
}
