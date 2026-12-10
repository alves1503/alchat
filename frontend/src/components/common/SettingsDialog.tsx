import { Monitor, Moon, Sun } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { cn } from "@/lib/utils";
import { type Theme, updateSettings, useSettings } from "@/stores/settings";

export function SettingsDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const settings = useSettings();
  const [key, setKey] = useState(settings.apiKey);
  const themes: { value: Theme; label: string; icon: React.ReactNode }[] = [
    { value: "light", label: "Claro", icon: <Sun /> },
    { value: "dark", label: "Escuro", icon: <Moon /> },
    { value: "system", label: "Sistema", icon: <Monitor /> },
  ];
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent title="Configurações" description="Preferências salvas apenas neste navegador.">
        <div className="space-y-5">
          <div className="space-y-2">
            <Label>Tema</Label>
            <div className="grid grid-cols-3 gap-2">
              {themes.map((t) => (
                <button
                  key={t.value}
                  type="button"
                  onClick={() => updateSettings({ theme: t.value })}
                  className={cn(
                    "flex items-center justify-center gap-2 rounded-lg border px-3 py-2 text-sm [&_svg]:size-4",
                    settings.theme === t.value ? "border-accent bg-accent-soft text-accent" : "border-line hover:bg-surface-2",
                  )}
                  aria-pressed={settings.theme === t.value}
                >
                  {t.icon}
                  {t.label}
                </button>
              ))}
            </div>
          </div>
          <form
            className="space-y-2"
            onSubmit={(e) => {
              e.preventDefault();
              updateSettings({ apiKey: key.trim() });
              onOpenChange(false);
            }}
          >
            <Label htmlFor="api-key">Chave administrativa</Label>
            <Input id="api-key" type="password" autoComplete="off" value={key} onChange={(e) => setKey(e.target.value)} placeholder="Valor de ADMIN_API_KEY no arquivo .env" />
            <p className="text-xs text-muted">
              Necessária para carregar modelos, editar datasets, treinar, avaliar e enviar documentos. O chat funciona sem ela.
            </p>
            <div className="flex justify-end pt-2">
              <Button type="submit" variant="primary">
                Salvar chave
              </Button>
            </div>
          </form>
        </div>
      </DialogContent>
    </Dialog>
  );
}
