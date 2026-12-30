import { useMutation, useQueryClient } from '@tanstack/react-query'
import { CalendarDays, LogOut, PhoneCall, Settings, Users } from 'lucide-react'
import { NavLink, Outlet, useLocation } from 'react-router'

import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { sessionQuery, signOut } from '../api/queries'
import { RecordPanel } from '../components/RecordPanel'

const PAGES = [
  { to: '/', label: 'Appointments', Icon: CalendarDays },
  { to: '/calls', label: 'Calls', Icon: PhoneCall },
  { to: '/patients', label: 'Patients', Icon: Users },
  { to: '/settings', label: 'Settings', Icon: Settings },
]

export function AppShell() {
  const client = useQueryClient()
  const wide = ['/', '/calendar'].includes(useLocation().pathname)
  const logout = useMutation({
    mutationFn: signOut,
    onSuccess: () => {
      client.setQueryData(sessionQuery.queryKey, { authenticated: false, expires_at: null })
      client.removeQueries({ predicate: query => query.queryKey[0] !== 'session' })
    },
  })
  return <div className="min-h-svh">
    <a href="#main" onClick={event => {
      event.preventDefault() // The hash holds the current page.
      document.getElementById('main')?.focus()
    }} className="sr-only z-50 bg-card p-3 focus:not-sr-only focus:fixed focus:left-2 focus:top-2">Skip to content</a>
    <header className="border-b bg-card">
      <div className={cn('mx-auto flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3', wide ? 'max-w-384' : 'max-w-3xl')}>
        <p className="font-semibold">Apollo Hospital <span className="ml-1 text-xs font-normal text-muted-foreground">Test data</span></p>
        <nav aria-label="Main" className="order-last flex w-full flex-wrap gap-1 sm:order-none sm:w-auto">
          {PAGES.map(({ to, label, Icon }) => <NavLink key={to} to={to} end={to === '/'} className={({ isActive }) => cn(
            'flex items-center gap-2 rounded-md px-2.5 py-2 text-sm font-medium text-muted-foreground hover:bg-muted hover:text-foreground',
            isActive && 'bg-accent text-accent-foreground hover:bg-accent hover:text-accent-foreground',
          )}><Icon aria-hidden className="size-4" />{label}</NavLink>)}
        </nav>
        <Button variant="ghost" size="sm" className="ml-auto" disabled={logout.isPending} onClick={() => logout.mutate()}><LogOut />Sign out</Button>
        {logout.isError && <p role="alert" className="w-full text-xs text-destructive">Couldn't sign out. Try again.</p>}
      </div>
    </header>
    <main id="main" tabIndex={-1} className={cn('mx-auto min-w-0 space-y-5 px-4 py-6 outline-none', wide ? 'max-w-384' : 'max-w-3xl')}><Outlet /></main>
    <RecordPanel />
  </div>
}
