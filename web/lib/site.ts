/** Static facts used before the profile API answers (page metadata, fallbacks). */
export const SITE = {
  name: "Simone Bitti",
  url: "https://askmycv.chat",
  repository: "https://github.com/simonebittidev/AskMyCv",
};

export const cn = (...classes: (string | false | null | undefined)[]) => classes.filter(Boolean).join(" ");
