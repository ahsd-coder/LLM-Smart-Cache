import { useState } from 'react'
import { Database, Zap, Settings } from 'lucide-react'
import IndexTab from './components/IndexTab'
import CacheTab from './components/CacheTab'
import SettingsTab from './components/SettingsTab'

type TabId = 'index' | 'cache' | 'settings'

interface TabConfig {
  id: TabId
  label: string
  icon: React.ReactNode
}

const TABS: TabConfig[] = [
  { id: 'index', label: '索引与数据', icon: <Database size={18} /> },
  { id: 'cache', label: '缓存速度对比', icon: <Zap size={18} /> },
  { id: 'settings', label: '设置', icon: <Settings size={18} /> },
]

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('index')

  return (
    <div className="app">
      <header className="app-header">
        <h1>
          <span className="logo-dot">◈</span> RedisVL Playground
        </h1>
        <nav className="tab-nav">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              className={`tab-btn ${activeTab === tab.id ? 'active' : ''}`}
              onClick={() => setActiveTab(tab.id)}
            >
              {tab.icon}
              <span>{tab.label}</span>
            </button>
          ))}
        </nav>
      </header>

      <main className="app-main">
        {activeTab === 'index' && <IndexTab />}
        {activeTab === 'cache' && <CacheTab />}
        {activeTab === 'settings' && <SettingsTab />}
      </main>
    </div>
  )
}
