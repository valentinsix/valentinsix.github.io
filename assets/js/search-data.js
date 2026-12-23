// get the ninja-keys element
const ninja = document.querySelector('ninja-keys');

// add the home and posts menu items
ninja.data = [{
    id: "nav-home",
    title: "Home",
    section: "Navigation",
    handler: () => {
      window.location.href = "/";
    },
  },{id: "nav-blog",
          title: "Blog",
          description: "",
          section: "Navigation",
          handler: () => {
            window.location.href = "/blog/";
          },
        },{id: "nav-publications",
          title: "Publications",
          description: "",
          section: "Navigation",
          handler: () => {
            window.location.href = "/publications/";
          },
        },{id: "nav-resources",
          title: "Resources",
          description: "",
          section: "Navigation",
          handler: () => {
            window.location.href = "/resources/";
          },
        },{id: "post-spectral-bias-and-memorization-in-diffusion-models",
        
          title: "Spectral Bias and Memorization in Diffusion Models",
        
        description: "Why diffusion models learn to generalize long before they memorize, and what &quot;coarse first&quot; really means.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/spectral/";
          
        },
      },{id: "post-scale-wavelets-and-the-curse-of-dimensionality",
        
          title: "Scale, Wavelets, and the Curse of Dimensionality",
        
        description: "Notes on Stéphane Mallat&#39;s Milner Award Lecture, and why separating data by scale might be the key to understanding deep networks.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/wavelets/";
          
        },
      },{id: "post-in-context-learning-learning-at-inference-time",
        
          title: "In-Context Learning: Learning at Inference Time",
        
        description: "A tour through what in-context learning is, how it emerged, and the theories for why it works.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/icl/";
          
        },
      },{id: "post-a-gentle-introduction-to-mechanistic-interpretability",
        
          title: "A Gentle Introduction to Mechanistic Interpretability",
        
        description: "Laying down the basics and justifying the existence of the field.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/mechinterp/";
          
        },
      },{id: "post-singular-learning-theory-and-developmental-interpretability",
        
          title: "Singular Learning Theory and Developmental Interpretability",
        
        description: "Explaining my basic understanding of SLT and how we can use it for interpretability.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/slt/";
          
        },
      },{id: "post-how-transformers-actually-work-from-first-principles-to-production",
        
          title: "How Transformers Actually Work: From First Principles to Production",
        
        description: "From attention mechanics to training, serving, and interpretability",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/transformers/";
          
        },
      },{id: "news-i-wrapped-up-my-research-internship-at-cea-list",
          title: 'I wrapped up my research internship at CEA-LIST!',
          description: "",
          section: "News",},{id: "news-i-started-my-last-semester-at-georgia-tech",
          title: 'I started my last semester at Georgia Tech!',
          description: "",
          section: "News",},{id: "news-i-graduated-from-georgia-tech",
          title: 'I graduated from Georgia Tech!',
          description: "",
          section: "News",},{id: "news-i-started-as-a-research-intern-at-the-max-planck-institute-for-intelligent-systems-with-bernhard-schölkopf",
          title: 'I started as a research intern at the Max Planck Institute for Intelligent...',
          description: "",
          section: "News",},{id: "news-new-preprint-learning-pomdp-world-models-from-observations-with-language-model-priors",
          title: 'New preprint: Learning POMDP World Models from Observations with Language-Model Priors.',
          description: "",
          section: "News",},{id: "news-i-started-my-phd-in-computer-science-at-the-university-of-virginia-advised-by-prof-hadi-daneshmand",
          title: 'I started my PhD in Computer Science at the University of Virginia, advised...',
          description: "",
          section: "News",},{id: "news-our-paper-learning-pomdp-world-models-from-observations-with-language-model-priors-was-accepted-to-neurips-2026-i-will-be-presenting-it-in-sydney",
          title: 'Our paper Learning POMDP World Models from Observations with Language-Model Priors was accepted...',
          description: "",
          section: "News",},{id: "news-new-preprint-ragcompass-generalizable-retriever-routing-via-reranking",
          title: 'New preprint: RAGCompass: Generalizable Retriever Routing via Reranking.',
          description: "",
          section: "News",},{id: "projects-project-1",
          title: 'project 1',
          description: "with background image",
          section: "Projects",handler: () => {
              window.location.href = "/projects/1_project/";
            },},{id: "projects-project-2",
          title: 'project 2',
          description: "a project with a background image and giscus comments",
          section: "Projects",handler: () => {
              window.location.href = "/projects/2_project/";
            },},{id: "projects-project-3-with-very-long-name",
          title: 'project 3 with very long name',
          description: "a project that redirects to another website",
          section: "Projects",handler: () => {
              window.location.href = "/projects/3_project/";
            },},{id: "projects-project-4",
          title: 'project 4',
          description: "another without an image",
          section: "Projects",handler: () => {
              window.location.href = "/projects/4_project/";
            },},{id: "projects-project-5",
          title: 'project 5',
          description: "a project with a background image",
          section: "Projects",handler: () => {
              window.location.href = "/projects/5_project/";
            },},{id: "projects-project-6",
          title: 'project 6',
          description: "a project with no image",
          section: "Projects",handler: () => {
              window.location.href = "/projects/6_project/";
            },},{id: "projects-project-7",
          title: 'project 7',
          description: "with background image",
          section: "Projects",handler: () => {
              window.location.href = "/projects/7_project/";
            },},{id: "projects-project-8",
          title: 'project 8',
          description: "an other project with a background image and giscus comments",
          section: "Projects",handler: () => {
              window.location.href = "/projects/8_project/";
            },},{id: "projects-project-9",
          title: 'project 9',
          description: "another project with an image 🎉",
          section: "Projects",handler: () => {
              window.location.href = "/projects/9_project/";
            },},{
        id: 'social-cv',
        title: 'CV',
        section: 'Socials',
        handler: () => {
          window.open("/assets/pdf/resume.pdf", "_blank");
        },
      },{
        id: 'social-email',
        title: 'email',
        section: 'Socials',
        handler: () => {
          window.open("mailto:%76%73%69%78%33@%67%61%74%65%63%68.%65%64%75", "_blank");
        },
      },{
        id: 'social-github',
        title: 'GitHub',
        section: 'Socials',
        handler: () => {
          window.open("https://github.com/valentinsix", "_blank");
        },
      },{
        id: 'social-linkedin',
        title: 'LinkedIn',
        section: 'Socials',
        handler: () => {
          window.open("https://www.linkedin.com/in/valentin-six", "_blank");
        },
      },{
        id: 'social-scholar',
        title: 'Google Scholar',
        section: 'Socials',
        handler: () => {
          window.open("https://scholar.google.com/citations?user=bDJt-yIAAAAJ", "_blank");
        },
      },];
