import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { QueryClientProvider } from '@tanstack/react-query'
import { HashRouter } from 'react-router'

import './theme.css'
import { HospitalApp } from './HospitalApp'
import { createQueryClient } from './api/queries'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <QueryClientProvider client={createQueryClient()}>
      <HashRouter>
        <HospitalApp />
      </HashRouter>
    </QueryClientProvider>
  </StrictMode>,
)
