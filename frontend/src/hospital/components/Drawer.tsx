import { useRef, type ReactNode } from 'react'
import * as Dialog from '@radix-ui/react-dialog'
import { X } from 'lucide-react'

import { Button } from '@/components/ui/button'

export function Drawer({ open, onClose, children }: { open: boolean; onClose: () => void; children: ReactNode }) {
  const opener = useRef<Element | null>(null)
  return <Dialog.Root open={open} onOpenChange={next => { if (!next) onClose() }}>
    <Dialog.Portal>
      <Dialog.Overlay className="fixed inset-0 z-40 bg-foreground/20" />
      <Dialog.Content aria-describedby={undefined}
        onOpenAutoFocus={() => { opener.current = document.activeElement }}
        onCloseAutoFocus={event => {
          event.preventDefault()
          // A refresh may have removed the opener while the panel was open.
          const target = opener.current?.isConnected && opener.current !== document.body ? opener.current : document.getElementById('main')
          if (target instanceof HTMLElement) target.focus()
        }}
        className="fixed inset-y-0 right-0 z-50 w-full max-w-sm space-y-6 overflow-y-auto border-l bg-card p-6 shadow-xl outline-none">
        {children}
        <Dialog.Close asChild>
          <Button variant="ghost" size="icon" aria-label="Close" className="absolute right-3 top-3"><X /></Button>
        </Dialog.Close>
      </Dialog.Content>
    </Dialog.Portal>
  </Dialog.Root>
}

export const DrawerTitle = ({ children }: { children: ReactNode }) =>
  <Dialog.Title className="pr-8 text-lg font-semibold">{children}</Dialog.Title>

export function Detail({ label, children }: { label: string; children: ReactNode }) {
  return <div className="flex justify-between gap-4"><dt className="text-muted-foreground">{label}</dt><dd className="text-right">{children}</dd></div>
}

/** Extra details that stay closed until someone wants them. */
export function More({ title, children }: { title: string; children: ReactNode }) {
  return <details className="border-t pt-4 text-sm">
    <summary className="cursor-pointer font-medium">{title}</summary>
    <div className="mt-3">{children}</div>
  </details>
}
