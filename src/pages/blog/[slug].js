import fs from "fs";
import matter from "gray-matter";
import md from "markdown-it";
import mdgh from "markdown-it-github-headings";
import mdhl from "markdown-it-highlightjs";
import Tags from "../../components/Tags";
import dateFormat from "dateformat";
import React, { useEffect } from 'react';
import Head from 'next/head';

export default function Post({ frontmatter, content, slug }) {
  useEffect(() => {
    const mathJax = window.MathJax;
    if (typeof mathJax?.typesetPromise === "function") {
      mathJax.typesetPromise().catch((error) => {
        console.error("MathJax could not typeset the blog post:", error);
      });
    }
  }, [content]);
  
  return (
    <div className="w-full flex justify-center py-5 pt-16 md:pt-5">
      <Head>
        {frontmatter.externalUrl && (
          <link rel="canonical" href={frontmatter.externalUrl} />
        )}
        {/* Add highlight.js CSS for styling code blocks */}
        <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.5.0/styles/atom-one-light.min.css" />
      </Head>
      <Tags
        title={frontmatter.title}
        desc={md({ html: true }).use(mdgh, {prefixHeadingIds: false}).render(content).slice(0, 157) + "..."}
        image={frontmatter.previewImg}
        slug={"/blog/" + slug}
      />
      <div className="container px-5" lang="en">
        <h1
          lang="en"
          style={{ hyphens: "auto" }}
          className="text-4xl md:text-4xl w-full font-bold break-words"
        >
          {frontmatter.title}
        </h1>
        <p className="text-xl pt-2 pb-2">
          by: {frontmatter.author},{" "}
          {dateFormat(frontmatter.date, "mmm dd, yyyy")}
        </p>
        <hr />
        <div
          className="pt-2 article"
          dangerouslySetInnerHTML={{
            __html: md({ html: true })
              .use(mdgh, {prefixHeadingIds: false})
              .use(mdhl)
              .render(content),
          }}
        />
      </div>
    </div>
  );
}

export async function getStaticProps({ params: { slug } }) {
  const fileName = fs.readFileSync(`blog/${slug}.md`, "utf-8");
  const { data: frontmatter, content } = matter(fileName);
  return {
    props: {
      frontmatter,
      content,
      slug,
    },
  };
}

export async function getStaticPaths() {
  const files = fs.readdirSync("blog");

  const paths = files.map((fileName) => ({
    params: {
      slug: fileName.replace(".md", ""),
    },
  }));

  return {
    paths,
    fallback: false,
  };
}
