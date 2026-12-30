import { useState, type ReactNode } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { sessionQuery, signIn } from '../api/queries'
import { ErrorState } from '../components/States'

export function AuthGate({ children }: { children: ReactNode }) {
  const session = useQuery(sessionQuery)
  if (session.isPending) return <p role="status" className="p-8 text-sm text-muted-foreground">Checking your sign-in…</p>
  if (!session.data) return <main className="mx-auto max-w-lg p-8">
    <ErrorState title="Apollo Hospital isn't available" error={session.error} onRetry={() => void session.refetch()} />
  </main>
  return session.data.authenticated ? children : <SignIn />
}

function SignIn() {
  const client = useQueryClient()
  const [token, setToken] = useState('')
  const login = useMutation({
    mutationFn: signIn,
    onSuccess: session => {
      client.removeQueries({ predicate: query => query.queryKey[0] !== 'session' })
      client.setQueryData(sessionQuery.queryKey, session)
    },
  })
  return <main className="grid min-h-svh place-items-center p-6">
    <form className="w-full max-w-sm space-y-5" onSubmit={event => {
      event.preventDefault()
      login.mutate(token.trim())
    }}>
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Apollo Hospital</h1>
        <p className="mt-1 text-sm text-muted-foreground">Sign in to view appointments, doctors and AI calls.</p>
      </div>
      <label className="grid gap-1.5 text-sm font-medium">
        Access token
        <Input type="password" autoComplete="off" autoFocus value={token} aria-invalid={login.isError}
          aria-describedby={login.isError ? 'sign-in-error' : undefined} onChange={event => setToken(event.target.value)} />
      </label>
      {login.isError && <p id="sign-in-error" role="alert" className="text-sm text-destructive">{login.error.message}</p>}
      <Button className="w-full" disabled={!token.trim() || login.isPending}>{login.isPending ? 'Signing in…' : 'Sign in'}</Button>
    </form>
  </main>
}
