// The frame around every page
import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Article agent",
  description: "Researches a topic and writes a short article with sources",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
