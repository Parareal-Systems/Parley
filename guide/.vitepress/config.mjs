import { defineConfig } from "vitepress";

// The Parley user guide: plain pages for people who use Parley, not for those who run it
// (that is the README). No outside requests: search is local and the fonts are the system's.

export default defineConfig({
  title: "Parley guide",
  srcExclude: ["README.md"],
  description: "How to chat with Parley's characters, make characters and scenarios of your own, and pick their voices.",
  lang: "en",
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
