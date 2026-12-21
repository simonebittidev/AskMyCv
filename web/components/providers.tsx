"use client";

import type { ReactNode } from "react";
import { I18nProvider } from "@/lib/i18n";
import { ThemeProvider } from "@/lib/theme";
import { ChatProvider } from "./chat/chat-store";

export function Providers({ children }: { children: ReactNode }) {
  return (
    <ThemeProvider>
      <I18nProvider>
        <ChatProvider>{children}</ChatProvider>
      </I18nProvider>
    </ThemeProvider>
  );
}
