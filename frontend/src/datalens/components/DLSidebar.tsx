import {
  Database,
  History,
  LayoutDashboard,
  PlusCircle,
  Settings,
  Sparkles,
  Wrench,
  CircleUserRound,
  type LucideIcon,
} from 'lucide-react'
import { NavLink } from 'react-router-dom'
import { DL_ROUTES } from '../routes'
import { cn } from '../../lib/utils'

interface NavItem {
  to: string
  label: string
  Icon: LucideIcon
  end?: boolean
}

const NAV_SECTIONS: { label: string; items: NavItem[] }[] = [
  {
    label: 'Query',
    items: [
      { to: DL_ROUTES.newQuery, label: 'New Query', Icon: PlusCircle, end: true },
      { to: DL_ROUTES.workspace, label: 'Workspace', Icon: LayoutDashboard, end: true },
      { to: DL_ROUTES.history, label: 'Query History', Icon: History },
    ],
  },
  {
    label: 'Data',
    items: [
      { to: DL_ROUTES.datasets, label: 'Datasets', Icon: Database },
      { to: DL_ROUTES.tools, label: 'MCP Tools', Icon: Wrench },
    ],
  },
  {
    label: 'System',
    items: [{ to: DL_ROUTES.settings, label: 'Settings', Icon: Settings }],
  },
]

interface DLSidebarProps {
  collapsed: boolean
  onToggle: () => void
}

export default function DLSidebar({ collapsed, onToggle }: DLSidebarProps) {
  return (
    <aside
      className="flex flex-col h-screen sticky top-0 shrink-0 overflow-hidden"
      style={{
        width: collapsed ? 68 : 'var(--dl-sidebar-width)',
        background: 'var(--dl-bg-sidebar)',
        borderRight: '1px solid var(--dl-border)',
      }}
      aria-label="DataLens navigation"
    >
      {/* Brand */}
      <div
        className="flex items-center gap-2.5 px-4 py-5 shrink-0"
        style={{ borderBottom: '1px solid var(--dl-border)' }}
      >
        <div
          className="flex items-center justify-center rounded-lg shrink-0"
          style={{
            width: 34,
            height: 34,
            background: 'rgba(167,199,231,0.12)',
            border: '1px solid rgba(167,199,231,0.25)',
          }}
        >
          <Sparkles size={17} color="var(--dl-accent)" />
        </div>
        {!collapsed && (
          <div className="min-w-0">
            <div className="text-[0.9375rem] font-bold tracking-tight" style={{ color: 'var(--dl-text)' }}>
              DataLens
            </div>
            <div className="text-[0.6875rem]" style={{ color: 'var(--dl-text-muted)' }}>
              Analytics Workspace
            </div>
          </div>
        )}
        <button
          className="dl-btn dl-btn-ghost dl-btn-sm ml-auto"
          onClick={onToggle}
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          style={{ padding: '0.3rem' }}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            {collapsed ? (
              <path d="M9 18l6-6-6-6" />
            ) : (
              <path d="M15 18l-6-6 6-6" />
            )}
          </svg>
        </button>
      </div>

      {/* Nav */}
      <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-5">
        {NAV_SECTIONS.map((section) => (
          <div key={section.label}>
            {!collapsed && (
              <div className="dl-label px-2.5 pb-1.5">{section.label}</div>
            )}
            <div className="space-y-0.5">
              {section.items.map(({ to, label, Icon, end }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={end}
                  className={({ isActive }) =>
                    cn(
                      'dl-nav-item',
                      isActive && 'active',
                      collapsed && 'justify-center !px-2',
                    )
                  }
                  title={collapsed ? label : undefined}
                >
                  <Icon size={18} />
                  {!collapsed && <span>{label}</span>}
                </NavLink>
              ))}
            </div>
          </div>
        ))}
      </nav>

      {/* Profile */}
      <div
        className="px-3 py-4 shrink-0"
        style={{ borderTop: '1px solid var(--dl-border)' }}
      >
        <div className={cn('dl-nav-item', 'cursor-default')}>
          <CircleUserRound size={18} />
          {!collapsed && (
            <div className="min-w-0">
              <div className="text-[0.8125rem] font-medium truncate" style={{ color: 'var(--dl-text)' }}>
                Local User
              </div>
              <div className="text-[0.6875rem]" style={{ color: 'var(--dl-text-muted)' }}>
                Self-hosted
              </div>
            </div>
          )}
        </div>
      </div>
    </aside>
  )
}
