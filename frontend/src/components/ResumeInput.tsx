import { useEffect, useId, useRef, useState } from 'react'
import { Button } from '@/components/ui/button'
import { ConversationError } from '@/lib/conversations'
import { interviews, type ResumeContacts, type ResumeFormat } from '@/lib/interviews'

type Upload = { name: string; status: 'reading' } | { name: string; status: 'ready'; pages: number | null } |
  { name: string; status: 'failed'; error: string }

export type ResumeContactUpdate = { status: 'cleared' | 'pending' | 'failed' } |
  { status: 'ready'; contacts: ResumeContacts; text: string }

interface ResumeInputProps {
  fileLimit: number
  textLimit: number
  disabled: boolean
  onTextChange: (text: string) => void
  onContactUpdate: (update: ResumeContactUpdate) => void
  onSessionExpired: (error: unknown) => void
}

const textareaStyle = 'mt-1 w-full rounded-md border border-input bg-background px-3 py-2 text-sm'

export function ResumeInput({ fileLimit, textLimit, disabled, onTextChange, onContactUpdate, onSessionExpired }: ResumeInputProps) {
  const id = useId()
  const browser = useRef<HTMLInputElement>(null)
  const request = useRef<AbortController | null>(null)
  const contactRequest = useRef<AbortController | null>(null)
  const contactTimer = useRef<number | undefined>(undefined)
  const [mode, setMode] = useState<'upload' | 'paste'>('upload')
  const [pasted, setPasted] = useState('')
  const [draft, setDraft] = useState('')
  const [upload, setUpload] = useState<Upload | null>(null)
  const [dragging, setDragging] = useState(false)
  const length = [...(mode === 'paste' ? pasted : draft).trim()].length

  useEffect(() => () => {
    request.current?.abort()
    contactRequest.current?.abort()
    window.clearTimeout(contactTimer.current)
  }, [])

  function cancelContactRequest() {
    window.clearTimeout(contactTimer.current)
    contactRequest.current?.abort()
    contactRequest.current = null
  }

  function applyText(text: string) {
    onTextChange([...text.trim()].length <= textLimit ? text : '')
  }

  function scheduleContacts(raw: string) {
    cancelContactRequest()
    const text = [...raw.trim()].slice(0, textLimit).join('')
    onContactUpdate({ status: text ? 'pending' : 'cleared' })
    if (!text) return
    const controller = new AbortController()
    contactRequest.current = controller
    contactTimer.current = window.setTimeout(() => {
      void interviews.resumeContacts(text, controller.signal).then(contacts => {
        if (contactRequest.current === controller) onContactUpdate({ status: 'ready', contacts, text })
      }).catch(error => {
        if (contactRequest.current !== controller) return
        if (error instanceof ConversationError && error.serverStatus === 401) onSessionExpired(error)
        else onContactUpdate({ status: 'failed' })
      })
    }, 350)
  }

  function clearUpload() {
    request.current?.abort()
    request.current = null
    setUpload(null)
    setDraft('')
  }

  function changeMode(next: typeof mode) {
    if (next === mode) return
    if (upload?.status === 'reading') clearUpload()
    setMode(next)
    onContactUpdate({ status: 'cleared' })
    const text = next === 'paste' ? pasted : draft
    applyText(text)
    scheduleContacts(text)
  }

  async function choose(files: FileList) {
    if (disabled || !files.length) return
    clearUpload()
    cancelContactRequest()
    onContactUpdate({ status: 'cleared' })
    onTextChange('')
    const file = files[0]
    const name = file.name.toLowerCase()
    const format: ResumeFormat | null = name.endsWith('.pdf') ? 'pdf' : name.endsWith('.docx') ? 'docx' : null
    const problem = files.length > 1 ? 'Choose one resume file.' : !format ? 'Choose a PDF or DOCX file.' :
      !file.size ? 'The selected file is empty.' : file.size > fileLimit ? 'The resume must be 10 MB or smaller.' : null
    if (problem || !format) {
      setUpload({ name: file.name, status: 'failed', error: problem ?? 'Choose a PDF or DOCX file.' })
      return
    }
    const controller = new AbortController()
    request.current = controller
    setUpload({ name: file.name, status: 'reading' })
    onContactUpdate({ status: 'pending' })
    try {
      const result = await interviews.extractResume(file, format,
        AbortSignal.any([controller.signal, AbortSignal.timeout(27_000)]))
      if (request.current !== controller) return
      setDraft(result.text)
      setUpload({ name: file.name, status: 'ready', pages: result.pages })
      applyText(result.text)
      onContactUpdate({ status: 'ready', contacts: result.contacts, text: [...result.text].slice(0, textLimit).join('') })
    } catch (error) {
      if (request.current !== controller) return
      if (error instanceof ConversationError && error.serverStatus === 401) onSessionExpired(error)
      else onContactUpdate({ status: 'failed' })
      setUpload({ name: file.name, status: 'failed', error: error instanceof ConversationError ? error.message :
        'Resume extraction did not finish. Try again or paste the text.' })
    } finally {
      if (request.current === controller) request.current = null
    }
  }

  return <fieldset className="space-y-3 rounded-lg border p-3 text-sm">
    <legend className="px-1 font-medium">Candidate resume</legend>
    <div className="flex flex-wrap gap-x-4 gap-y-2">
      <label className="flex items-center gap-2"><input name={id} type="radio" checked={mode === 'upload'}
        onChange={() => changeMode('upload')} />Upload Resume</label>
      <label className="flex items-center gap-2"><input name={id} type="radio" checked={mode === 'paste'}
        onChange={() => changeMode('paste')} />Paste Resume Text</label>
    </div>
    {mode === 'upload' && <>
      <div className={`rounded-md border border-dashed p-3 ${dragging ? 'border-primary bg-accent' : 'border-input'}`}
        onDragOver={event => { event.preventDefault(); event.dataTransfer.dropEffect = 'copy'; setDragging(true) }}
        onDragLeave={() => setDragging(false)} onDrop={event => {
          event.preventDefault(); setDragging(false); void choose(event.dataTransfer.files)
        }}>
        <p className="text-muted-foreground">Drop a PDF or DOCX here. Maximum 10 MB.</p>
        <input ref={browser} type="file" accept=".pdf,.docx" aria-label="Resume file" className="hidden"
          onChange={event => { if (event.target.files) void choose(event.target.files); event.target.value = '' }} />
        <div className="mt-2 flex flex-wrap gap-2">
          <Button type="button" size="sm" variant="outline" onClick={() => browser.current?.click()}>
            {upload ? 'Replace file' : 'Browse files'}
          </Button>
          {upload && <Button type="button" size="sm" variant="ghost" onClick={() => {
            clearUpload(); cancelContactRequest(); onTextChange(''); onContactUpdate({ status: 'cleared' })
          }}>
            Remove file
          </Button>}
        </div>
      </div>
      {upload && <p className="break-words font-medium">{upload.name}</p>}
      {upload?.status === 'reading' && <p role="status">Extracting resume text…</p>}
      {upload?.status === 'failed' && <p role="alert" className="text-destructive">{upload.error}</p>}
      {upload?.status === 'ready' && <>
        <p role="status" className="text-muted-foreground">{length > textLimit ? 'Shorten the extracted text' : length ? 'Resume ready' : 'Resume text is empty'}
          {upload.pages === null ? '' : ` · ${upload.pages} ${upload.pages === 1 ? 'page' : 'pages'}`}</p>
        <label htmlFor={id + '-preview'} className="block">Extracted resume preview</label>
        <textarea id={id + '-preview'} className={textareaStyle} rows={8} value={draft} aria-describedby={id + '-length'}
          onChange={event => {
            const text = event.target.value
            setDraft(text); applyText(text); scheduleContacts(text)
          }} />
      </>}
    </>}
    {mode === 'paste' && <>
      <label htmlFor={id + '-paste'} className="block">Resume text</label>
      <textarea id={id + '-paste'} className={textareaStyle} rows={5} required value={pasted} aria-describedby={id + '-length'}
        onChange={event => {
          const text = event.target.value
          setPasted(text)
          applyText(text)
          scheduleContacts(text)
        }} />
    </>}
    {(mode === 'paste' || upload?.status === 'ready') && <p id={id + '-length'}
      className={length > textLimit ? 'text-destructive' : 'text-muted-foreground'}>
      {length.toLocaleString()} / {textLimit.toLocaleString()} characters
      {length > textLimit && '. Shorten the text to the relevant experience before using it.'}
    </p>}
  </fieldset>
}
