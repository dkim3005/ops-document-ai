import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Ops Document AI",
  description: "Document extraction & SOP assistant for Investment Operations",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <div className="shell">{children}</div>
      </body>
    </html>
  );
}
