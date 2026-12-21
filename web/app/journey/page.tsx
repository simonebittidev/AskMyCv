import type { Metadata } from "next";
import { JourneyView } from "@/components/journey-view";

export const metadata: Metadata = { title: "Journey" };

export default function JourneyPage() {
  return <JourneyView />;
}
