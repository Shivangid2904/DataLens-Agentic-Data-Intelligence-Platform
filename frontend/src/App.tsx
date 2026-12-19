import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import AppShell from './components/layout/AppShell'
import OverviewPage from './pages/OverviewPage'
import LibraryPage from './pages/LibraryPage'
import ChatPage from './pages/ChatPage'
import HistoryPage from './pages/HistoryPage'
import StatusPage from './pages/StatusPage'
import DLAppShell from './datalens/components/DLAppShell'
import WorkspacePage from './datalens/pages/WorkspacePage'
import NewQueryPage from './datalens/pages/NewQueryPage'
import DLHistoryPage from './datalens/pages/HistoryPage'
import DatasetsPage from './datalens/pages/DatasetsPage'
import ToolsPage from './datalens/pages/ToolsPage'
import SettingsPage from './datalens/pages/SettingsPage'
import { ROUTES } from './routes/routes'
import { DL_ROUTES } from './datalens/routes'

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<AppShell />}>
          <Route path={ROUTES.overview} element={<OverviewPage />} />
          <Route path={ROUTES.library} element={<LibraryPage />} />
          <Route path={ROUTES.chat} element={<ChatPage />} />
          <Route path={ROUTES.history} element={<HistoryPage />} />
          <Route path={ROUTES.status} element={<StatusPage />} />
          <Route path="*" element={<Navigate to={ROUTES.overview} replace />} />
        </Route>
        {/* DataLens analytics workspace (Stage 12) */}
        <Route element={<DLAppShell />}>
          <Route path={DL_ROUTES.workspace} element={<WorkspacePage />} />
          <Route path={DL_ROUTES.newQuery} element={<NewQueryPage />} />
          <Route path={DL_ROUTES.history} element={<DLHistoryPage />} />
          <Route path={DL_ROUTES.datasets} element={<DatasetsPage />} />
          <Route path={DL_ROUTES.tools} element={<ToolsPage />} />
          <Route path={DL_ROUTES.settings} element={<SettingsPage />} />
          {/* Catch unknown /datalens/* sub-paths — redirect to workspace */}
          <Route path="/datalens/*" element={<Navigate to={DL_ROUTES.workspace} replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
