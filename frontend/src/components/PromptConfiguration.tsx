import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { defaultAgentPrompt, type AgentPromptConfig, type PromptCatalog, type PromptProfile, type PromptVersion } from '@/lib/conversations'

const fieldClass = 'w-full rounded-md border border-input bg-background px-3 py-2 text-sm'

export function PromptConfiguration({ catalog, welcome, value, onChange }: {
  catalog: PromptCatalog
  welcome: string
  value: AgentPromptConfig
  onChange: (changes: Partial<AgentPromptConfig>) => void
}) {
  function selectProfile(profile: PromptProfile) {
    const defaults = catalog.profiles[profile]
    onChange({ prompt_profile: profile, conversation_objective: defaults.objective, speaking_style: defaults.speaking_style, call_purpose: null })
  }

  return (
    <section aria-labelledby="prompt-configuration-heading" className="space-y-3 rounded-lg border p-3 sm:col-span-2">
      <h3 id="prompt-configuration-heading" className="text-sm font-medium">Prompt configuration</h3>
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="space-y-1 text-sm">Prompt profile
          <select className={fieldClass} value={value.prompt_profile} onChange={(event) => selectProfile(event.target.value as PromptProfile)}>
            {Object.entries(catalog.profiles).map(([key, profile]) => <option key={key} value={key}>{profile.label}</option>)}
          </select>
        </label>
        <label className="space-y-1 text-sm">Prompt version
          <select className={fieldClass} value={value.prompt_version}
            onChange={(event) => onChange({ prompt_version: event.target.value as PromptVersion })}>
            {Object.entries(catalog.versions).map(([key, label]) => <option key={key} value={key}>{label} ({key})</option>)}
          </select>
        </label>
      </div>
      <details className="space-y-3">
        <summary className="cursor-pointer text-sm font-medium">Agent and business details</summary>
        <div className="grid gap-3 sm:grid-cols-2">
          <label className="space-y-1 text-sm">Agent name
            <Input value={value.agent_name} maxLength={50} required onChange={(event) => onChange({ agent_name: event.target.value })} />
          </label>
          <label className="space-y-1 text-sm">Company name
            <Input value={value.company_name} maxLength={100} required onChange={(event) => onChange({ company_name: event.target.value })} />
          </label>
          <label className="space-y-1 text-sm sm:col-span-2">Conversation objective
            <Input value={value.conversation_objective} maxLength={600} onChange={(event) => onChange({ conversation_objective: event.target.value })} />
          </label>
          <label className="space-y-1 text-sm sm:col-span-2">Verified call purpose
            <Input value={value.call_purpose ?? ''} maxLength={240}
              placeholder={value.prompt_profile === 'general' ? 'Introduce Aira, the default purpose' : 'Enter the confirmed reason for this call'}
              onChange={(event) => onChange({ call_purpose: event.target.value || null })} />
          </label>
          <label className="space-y-1 text-sm sm:col-span-2">Preferred speaking style
            <Input value={value.speaking_style} maxLength={200} onChange={(event) => onChange({ speaking_style: event.target.value })} />
          </label>
          <label className="space-y-1 text-sm sm:col-span-2">Business instructions
            <textarea className={fieldClass} value={value.business_instructions} rows={4} maxLength={6000}
              onChange={(event) => onChange({ business_instructions: event.target.value })} />
          </label>
          <label className="space-y-1 text-sm sm:col-span-2">Business reference notes
            <textarea className={fieldClass} value={value.business_knowledge} rows={3} maxLength={3000}
              onChange={(event) => onChange({ business_knowledge: event.target.value })} />
          </label>
          <label className="space-y-1 text-sm sm:col-span-2">Welcome message
            <textarea className={fieldClass} rows={2} maxLength={500} value={value.welcome_message} required
              onChange={(event) => onChange({ welcome_message: event.target.value })} />
          </label>
        </div>
      </details>
      <Button type="button" variant="outline" size="sm" onClick={() => onChange(defaultAgentPrompt(catalog, welcome))}>Reset prompt to default</Button>
    </section>
  )
}
