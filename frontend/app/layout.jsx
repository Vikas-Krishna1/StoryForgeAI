import "./globals.css";

export const metadata = {
  title: "StoryForge — Writing Studio",
  description: "A focused workspace for stories, chapters, and ideas.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
