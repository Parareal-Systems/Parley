import { defineConfig } from "vitepress";

// The Parley user guide: plain pages for people who use Parley, not for those who run it
// (that is the README). No outside requests: search is local and the fonts are the system's.
const MARK = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath d='M1 2h14v10H7l-4 3v-3H1z' fill='%232b59c3'/%3E%3C/svg%3E";

export default defineConfig({
  title: "Parley guide",
  srcExclude: ["README.md"],
  description: "How to chat with Parley's characters, make characters and scenarios of your own, and pick their voices.",
  lang: "en",
  head: [["link", { rel: "icon", href: MARK }]],
  markdown: {
    // Inline code as it is written: without v-pre, Vue would fill in {{char}} and {{user}} with nothing
    config(md) {
      const inline = md.renderer.rules.code_inline;
      md.renderer.rules.code_inline = (tokens, i, ...rest) => {
        tokens[i].attrSet("v-pre", "");
        return inline(tokens, i, ...rest);
      };
    },
  },
  themeConfig: {
    logo: "/logo.svg",
    nav: [{ text: "Guide", link: "/start", activeMatch: "^/(?!$)" }],
    sidebar: [
      { text: "The basics", items: [
        { text: "Your first chat", link: "/start" },
        { text: "Chatting", link: "/chatting" },
        { text: "Talking out loud", link: "/talking" },
      ] },
      { text: "Make it yours", items: [
        { text: "Characters", link: "/characters" },
        { text: "Scenarios", link: "/scenarios" },
        { text: "Voices", link: "/voices" },
      ] },
      { text: "Good to know", items: [
        { text: "What is kept", link: "/keeping" },
        { text: "Settings", link: "/settings" },
        { text: "When something is wrong", link: "/help" },
      ] },
    ],
    outline: { label: "On this page" },
    docFooter: { prev: "Previous", next: "Next" },
    search: { provider: "local" },
  },
});
