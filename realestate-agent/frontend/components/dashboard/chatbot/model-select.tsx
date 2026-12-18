'use client';

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import type { VoiceCatalogEntry, VoiceModelKind } from '@/lib/api-client';

const SERVICE_DEFAULT = '__service_default__';

/** The catalog models of one kind, plus "Service default" (an empty value). The current value
 * stays selectable when the catalog is missing or doesn't list it (service down, run deleted). */
export function ModelSelect({
  id,
  kind,
  catalog,
  value,
  onChange,
  invalid,
  describedBy,
}: {
  id: string;
  kind: VoiceModelKind;
  catalog: VoiceCatalogEntry[] | undefined;
  value: string;
  onChange: (slug: string) => void;
  invalid?: boolean;
  describedBy?: string;
}) {
  const entries = (catalog ?? []).filter((entry) => entry.kind === kind);
  const unlisted = value && !entries.some((entry) => entry.slug === value);
  return (
    <Select
      value={value || SERVICE_DEFAULT}
      onValueChange={(next) => onChange(next === SERVICE_DEFAULT ? '' : next)}
    >
      <SelectTrigger
        id={id}
        aria-describedby={describedBy}
        aria-invalid={invalid || undefined}
        className="w-full"
      >
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        <SelectItem value={SERVICE_DEFAULT}>Service default</SelectItem>
        {unlisted && <SelectItem value={value}>{value}</SelectItem>}
        {entries.map((entry) => (
          <SelectItem key={entry.slug} value={entry.slug}>
            {entry.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

export { SERVICE_DEFAULT };
