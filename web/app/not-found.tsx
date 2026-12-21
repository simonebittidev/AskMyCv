import Link from "next/link";

export default function NotFound() {
  return (
    <div className="mx-auto grid min-h-[60dvh] max-w-md place-items-center px-6 text-center">
      <div>
        <p className="font-serif text-7xl text-accent">404</p>
        <p className="mt-3 text-muted">This page does not exist · Questa pagina non esiste</p>
        <Link href="/" className="mt-6 inline-block rounded-full bg-ink px-4 py-2 text-sm text-bg">
          Ask My CV
        </Link>
      </div>
    </div>
  );
}
